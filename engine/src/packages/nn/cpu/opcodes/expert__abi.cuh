#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_EXPERT__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_EXPERT__ABI_CUH
/* ══ THE EXPERT MATVEC AT FULL PRECISION, ON THE PROGRAM'S SIDE ══════════════════════════════════════
 * The checks are its body's in `expert__impl.cuh`, refusing a bad shape with the expert's own word; the
 * arithmetic is the door's. ▶ `vector__abi.cuh` for the shape and the refusals. */

#include "../../../sys/cpu/closure_bindings__header.cuh"   /* a counter's name made as the composer makes it */
#include "../doors.cuh"
#include <stdlib.h>                                /* a note's rows read across: malloc, free */
#include <string.h>                                /* ...and their picks taken from them and put back: memcpy */

/* ── ⭐⭐⭐ THE fp16 MATVEC — ▶ `expert__header.cuh` for why it is its own verb ──────────────────────── */
/* `(nn__expert__multiply_fp16 W x out rows cols)` — MARKED FOR RETIREMENT (→ nn__vector__matrix_multiply_vector, an fp16 matrix): `out = W x`, W rows × cols as stored, every operand
 * fp16 and the accumulator fp32. */
static sys__heap_node nn_abi__expert__multiply_fp16(const sys__heap_node* argv, unsigned argc,
                                                     sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t w_at = 0, x_at = 0, d_at = 0, w_room = 0, x_room = 0, d_room = 0;
    if (argv[3].dtype != SYS__KIND__VALUE_INT || argv[4].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &w_at, &w_room)
     || !nn__primitives__room(&argv[1], &x_at, &x_room)
     || !nn__primitives__room(&argv[2], &d_at, &d_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t rows = argv[3].args[0], cols = argv[4].args[0];
    if (rows == 0ull || cols == 0ull) return sys__engine__abi__error(NN__EXPERT__FAULT_SHAPE);
    if (rows > UINT64_MAX / cols) return sys__engine__abi__error(NN__EXPERT__FAULT_SHAPE);
    if (!nn__primitives__fits(rows * cols, w_room)
     || !nn__primitives__fits(cols, x_room)
     || !nn__primitives__fits(rows, d_room)) return sys__engine__abi__error(NN__EXPERT__FAULT_SHAPE);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__expert__multiply_fp16((uint16_t*)(uintptr_t)d_at, (const uint16_t*)(uintptr_t)w_at, (const uint16_t*)(uintptr_t)x_at,
                                rows, cols, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__expert__multiply_fp16)

/* `(nn__element_cache__counter name:name [rank:int])` — answers int: one of the element cache's counts, by its name:
 * 'misses
 * (reads a pick had to ask for itself), 'predicted (reads a prediction queued) and 'predicted_used (of those, the ones a
 * pick then asked for), 'wait_ns and 'waits (the time a layer waited on its reads, and how many times), 'promoted
 * (promotions queued), 'land_ns and 'landed (the time from a promotion's read queued to its landing, over how many),
 * 'picked_arriving (picks whose expert was still on its way to the card), 'picks and 'hits (a card tier's picks, and
 * those the card held), 'card_hits with a `rank` (the picks a group's card computed), 'busiest and 'group_visits (the
 * most one card of a group computed, summed over its visits, and those visits), 'in_place (promotions copied straight
 * from registered RAM), 'read_busy_ns and 'reads_done (the disk's time on its reads, over how many), 'ahead_on_card and
 * 'read_back_dropped (a one-way tier's guesses read ahead of an expert its card holds, and read-backs dropped),
 * 'handed_down (experts a borrowed tier's give-back copied from its card into RAM). A name it does not keep is refused
 * (OPCL), a rank given to any other or missing from 'card_hits (OPCA), a rank past a group's cards (NPBN). ⚖ 2026-12-06
 * *"use names for the counters"*: nn's own fixed set, so the verb knows the names — nothing to bind. */
static sys__heap_node nn_abi__element_cache__counter(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    static const struct { const char* spelled; unsigned count; } counts[] = {
        {"misses", NN__EXPERT__COUNT_MISSES},
        {"predicted", NN__EXPERT__COUNT_PREDICTED},
        {"predicted_used", NN__EXPERT__COUNT_PREDICTED_USED},
        {"wait_ns", NN__EXPERT__COUNT_WAIT_NS},
        {"waits", NN__EXPERT__COUNT_WAITS},
        {"promoted", NN__EXPERT__COUNT_PROMOTED},
        {"land_ns", NN__EXPERT__COUNT_LAND_NS},
        {"landed", NN__EXPERT__COUNT_LANDED},
        {"picked_arriving", NN__EXPERT__COUNT_PICKED_ARRIVING},
        {"picks", NN__EXPERT__COUNT_PICKS},
        {"hits", NN__EXPERT__COUNT_HITS},
        {"card_hits", NN__EXPERT__COUNT_CARD_HITS},
        {"busiest", NN__EXPERT__COUNT_BUSIEST},
        {"group_visits", NN__EXPERT__COUNT_GROUP_VISITS},
        {"in_place", NN__EXPERT__COUNT_IN_PLACE},
        {"read_busy_ns", NN__EXPERT__COUNT_READ_BUSY_NS},
        {"reads_done", NN__EXPERT__COUNT_READS_DONE},
        {"ahead_on_card", NN__EXPERT__COUNT_AHEAD_ON_CARD},
        {"read_back_dropped", NN__EXPERT__COUNT_READ_BACK_DROPPED},
        {"handed_down", NN__EXPERT__COUNT_HANDED_DOWN}
    };
    if (argc != 1u && argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argc == 2u && argv[1].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    for (const auto& entry : counts) {
        uint64_t length = 0ull;
        while (entry.spelled[length] != '\0') ++length;
        sys__heap_node name;
        if (!sys__closure_bindings__quoted_name(ctx->base, (const uint8_t*)entry.spelled, length, &name))
            return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
        if (name.dtype != argv[0].dtype || name.args[0] != argv[0].args[0]) continue;
        const bool ranked = entry.count == NN__EXPERT__COUNT_CARD_HITS;
        if (ranked != (argc == 2u)) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
        const uint64_t rank = ranked ? argv[1].args[0] : 0ull;
        if (rank >= NN__EXPERT_TIER__RANKS_MAX) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
        sys__heap_node answer = sys__heap_node__nothing();
        answer.dtype = SYS__KIND__VALUE_INT; answer.args[0] = nn__expert__count((unsigned)(entry.count + rank));
        return answer;
    }
    return sys__engine__abi__error(SYS__OPCODES__FAULT_NOT_LISTED);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__element_cache__counter)

/* ── ⭐⭐ THE LRU'S WORDS ─────────────────────────────────────────────────────────────────────────────────────
 * request -> how many are on their way. Each expert of `picks` (a node
 * array of expert numbers, at most 16) is asked for: a resident one is touched, a missing one gets a slot —
 * never another of `picks`' — and its read is queued. Settle the layer before using the ones on their way.
 * prefetch -> the same, as a PREDICTION: counted apart, and a pick
 *   asking for it later is what makes it a prediction that came true.
 * settle -> `#t` when every read of the band has arrived and been admitted. */
#define NN__EXPERT__ASK_MAX 16u
static sys__heap_node nn__expert__zzprivate_ask(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx, bool predicted) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || argv[1].dtype != SYS__KIND__VALUE_INT
     || !sys__heap_node__carries_reference(argv[2].dtype) || !sys__node_array__is(argv[2].args[0])
     || !sys__heap_node__carries_reference(argv[3].dtype) || !sys__node_array__is(argv[3].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    nn__expert__backing backing = {};
    if (!nn__expert__backing_of(argv[3].args[0], &backing)) return sys__engine__abi__error(NN__EXPERT__FAULT_BACKING);
    const uint64_t layer = argv[0].args[0], type = argv[1].args[0], picks = argv[2].args[0];
    const uint64_t n = sys__node_array__length(picks);
    if (n > NN__EXPERT__ASK_MAX) return sys__engine__abi__error(NN__EXPERT__FAULT_SPAN);
    uint64_t ids[NN__EXPERT__ASK_MAX];
    sys__node_array_walk pw;
    if (!sys__node_array__walk(picks, 0ull, &pw)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    for (uint64_t j = 0u; j < n; ++j, sys__node_array__next(&pw)) {
        const sys__heap_node* p = sys__node_array__walk_cell(&pw);
        if (p == 0 || p->dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
        ids[j] = p->args[0];
    }
    uint64_t arriving = 0u;
    for (uint64_t j = 0u; j < n; ++j) {
        const int got = nn__expert__request(ctx->family, layer, type, ids[j], &backing, predicted,
                                            predicted ? 0 : ids, predicted ? 0u : (unsigned)n, 0);
        if (got == NN__EXPERT__REFUSED && !predicted) return sys__engine__abi__error(NN__EXPERT__FAULT_ABSENT);
        if (got == NN__EXPERT__ARRIVING) ++arriving;
    }
    sys__heap_node answer = sys__heap_node__nothing();
    answer.dtype = SYS__KIND__VALUE_INT; answer.args[0] = arriving;
    return answer;
}
/* `(nn__element_cache__request layer:int nn__element_cache__type:int picks:node_array backing:node_array)` — answers
 * int: the
 * experts of `picks` (at most 16) asked for: a resident one touched, a missing one given a slot (never another of `picks`')
 * and its read from where `backing` says the pack keeps it queued on the loader's threads; answers how many are on their
 * way. Settle the layer before using them. */
static sys__heap_node nn_abi__element_cache__request(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__expert__zzprivate_ask(argv, argc, ctx, false);
}
/* `(nn__element_cache__prefetch layer:int nn__element_cache__type:int picks:node_array backing:node_array)` — answers
 * int: the
 * same as request, as a prediction: counted apart, and a pick asking for it later is what makes it one that came true. */
static sys__heap_node nn_abi__element_cache__prefetch(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__expert__zzprivate_ask(argv, argc, ctx, true);
}
/* `(nn__element_cache__settle layer:int nn__element_cache__type:int)` — answers truth: #t when every read of the
 * layer's band of
 * that type has arrived and been assigned. */
static sys__heap_node nn_abi__element_cache__settle(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || argv[1].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__opcodes__truth(nn__expert__settle(argv[0].args[0], argv[1].args[0]));
}
SYS__ENGINE__ABI__ENTRY(nn_abi__element_cache__request)
SYS__ENGINE__ABI__ENTRY(nn_abi__element_cache__prefetch)
SYS__ENGINE__ABI__ENTRY(nn_abi__element_cache__settle)

/* ── ⭐ A CARD'S TIER GIVEN ITS SHARE OF A PROMPT CHUNK ─────────────────────────────────────────────────────────────────
 * `(nn__expert_tier__note hands:buffer tier:nn__expert_tier layer:int rows:int row_bytes:int picks_at:int line:int)` —
 * answers buffer: a card's tier given its share of a prompt chunk's picks, before the CPUs are handed theirs: `rows`
 * rows of a
 * model's hands, each `row_bytes` bytes, a row's picks `top_k` integers at byte `picks_at` of it, noted by the card whose
 * tier `tier` holds for this worker; answers `hands`. ⚖ *"draw a line on the experts that makes no sense to compute on the gpu and
 * we compute them on the cpu, then we start computing from the ones that are lower hits and move up"*: every call
 * recorded, every expert the card holds taken, and every other one the chunk picked `line` times or more (the
 * program's, measured at boot) copied there from the fewest picks to the most (▶ `nn__expert_tier__chunk`); each pick
 * the card takes marked held in its row, its number plus `experts`, which the CPUs skip. */
static sys__heap_node nn_abi__expert_tier__note(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t hands = 0, h_room = 0;
    if (!nn__primitives__room(&argv[0], &hands, &h_room) || !sys__heap_node__carries_reference(argv[1].dtype)
     || argv[2].dtype != SYS__KIND__VALUE_INT || argv[3].dtype != SYS__KIND__VALUE_INT || argv[4].dtype != SYS__KIND__VALUE_INT
     || argv[5].dtype != SYS__KIND__VALUE_INT || argv[6].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    nn__expert_tier tier;
    if (!nn__expert_tier__of(argv[1].args[0], argv[2].args[0], &tier)) return sys__engine__abi__error(NN__EXPERT__FAULT_TIER);
    const uint64_t n = argv[3].args[0], row = argv[4].args[0], picks = argv[5].args[0], K = tier.top_k;
    if (n == 0u || row == 0u || picks > row || 8u * K > row - picks || n > h_room / row)
        return sys__engine__abi__error(NN__EXPERT__FAULT_SPAN);
    uint64_t* chosen = (uint64_t*)malloc(sizeof(uint64_t) * n * K);
    if (chosen == 0) return sys__engine__abi__error(NN__EXPERT__FAULT_ROOM);
    uint64_t fault = 0u;
    /* ⭐ THE PICKS ALONE CROSS: gathered on the worker into a landing of their own, read, marked, written back and put in
     *   their rows there — the rows whole through RAM were ~10 s of a group's 10,000-position prompt (NN-115 ④). Rows
     *   whose picks are not on a half's boundary are read across whole and written back so. */
    const nn__dispatcher* nn = row % 2u == 0u && picks % 2u == 0u ? nn__dispatcher__for(ctx) : 0;
    void* landing = 0;
    if (nn != 0 && sys__memory__allocate(ctx->family, &landing, (size_t)(8u * n * K))) {
        nn->nn__matrix__copy((uint16_t*)landing, 4u * K, (const uint16_t*)(uintptr_t)(hands + picks), row / 2u, 4u * K, n);
        if (!sys__memory__read(ctx->family, chosen, landing, (size_t)(8u * n * K))) fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
        if (fault == 0u && !nn__expert_tier__chunk(ctx->family, &tier, chosen, n, argv[6].args[0])) fault = NN__EXPERT__FAULT_ABSENT;
        if (fault == 0u && !sys__memory__write(ctx->family, landing, chosen, (size_t)(8u * n * K)))
            fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
        if (fault == 0u)
            nn->nn__matrix__copy((uint16_t*)(uintptr_t)(hands + picks), row / 2u, (const uint16_t*)landing, 4u * K, 4u * K, n);
        /* the landing given back once the card has put the picks in their rows */
        if (!sys__device__completed(ctx->family) && fault == 0u) fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
        sys__memory__free(ctx->family, landing);
        free(chosen);
        return fault != 0u ? sys__engine__abi__error(fault) : nn_abi__answer__operand(&argv[0]);
    }
    uint8_t* rows_seen = (uint8_t*)malloc((size_t)(n * row));   /* the rows read across at once, and written back so */
    if (rows_seen == 0) { free(chosen); return sys__engine__abi__error(NN__EXPERT__FAULT_ROOM); }
    if (!sys__memory__read(ctx->family, rows_seen, (const void*)(uintptr_t)hands, (size_t)(n * row)))
        fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
    for (uint64_t r = 0u; r < n && fault == 0u; ++r) memcpy(chosen + r * K, rows_seen + r * row + picks, (size_t)(8u * K));
    if (fault == 0u && !nn__expert_tier__chunk(ctx->family, &tier, chosen, n, argv[6].args[0])) fault = NN__EXPERT__FAULT_ABSENT;
    for (uint64_t r = 0u; r < n && fault == 0u; ++r) memcpy(rows_seen + r * row + picks, chosen + r * K, (size_t)(8u * K));
    if (fault == 0u && !sys__memory__write(ctx->family, (void*)(uintptr_t)hands, rows_seen, (size_t)(n * row)))
        fault = NN__PRIMITIVES__FAULT_NO_DEVICE;
    free(chosen); free(rows_seen);
    return fault != 0u ? sys__engine__abi__error(fault) : nn_abi__answer__operand(&argv[0]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__expert_tier__note)

/* ── ⭐ THE CPUS DONE: THE HELD PROMOTIONS GO ─────────────────────────────────────────────────────────────────────────
 * `(nn__expert_tier__written tier:nn__expert_tier)` — answers nn__expert_tier: the CPUs done with a layer: said by the
 * card's
 * program once the CPUs have handed back
 * a layer's experts: where promotions are held until then (`SILVANN_HOLD_PROMOTIONS`, ▶ loader__impl's `hold_gathers`)
 * they go now, while the card computes the next attention and not against the CPUs' experts for the memory. With
 * nothing held it does nothing. */
static sys__heap_node nn_abi__expert_tier__written(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__heap_node__carries_reference(argv[0].dtype)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    nn__expert_tier__written();
    return nn_abi__answer__operand(&argv[0]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__expert_tier__written)

/* ── ⭐⭐ SLOTS BORROWED BY A TYPE (NN-93) — ⚖ 2026-12-06 *"yes, borrow and borrowed_in_use, go ahead"* ─────────────────
 * `(nn__element_cache__borrow nn__element_cache__type:int depth:int ends:node_array)` — answers int: runs of memory the
 * KV
 * cache has not reached, added to a type as slots, none in use yet: `ends` a node array of integers, each the end of a
 * run of `depth` slots in this worker's arena (▶ `nn__expert__lend`); answers how many slots were borrowed. */
static sys__heap_node nn_abi__element_cache__borrow(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || argv[1].dtype != SYS__KIND__VALUE_INT || !sys__heap_node__carries_reference(argv[2].dtype))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t list = argv[2].args[0], regions = sys__node_array__length(list);
    if (regions == 0u || regions > NN__EXPERT__LENT_MAX_REGIONS) return sys__engine__abi__error(NN__EXPERT__FAULT_LEND);
    uint64_t ends[NN__EXPERT__LENT_MAX_REGIONS];
    for (uint64_t r = 0u; r < regions; ++r) {
        const sys__heap_node n = sys__node_array__borrow(list, r);
        if (n.dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
        ends[r] = n.args[0];
    }
    if (!nn__expert__lend(argv[0].args[0], regions, argv[1].args[0], ends)) return sys__engine__abi__error(NN__EXPERT__FAULT_LEND);
    sys__heap_node answer = sys__heap_node__nothing();
    answer.dtype = SYS__KIND__VALUE_INT;
    answer.args[0] = regions * argv[1].args[0];
    return answer;
}
SYS__ENGINE__ABI__ENTRY(nn_abi__element_cache__borrow)

/* `(nn__element_cache__borrowed_in_use nn__element_cache__type:int [count:int] [tier:nn__expert_tier])` — answers int:
 * how many
 * of the type's borrowed slots are in use: given `count`, that many — more threaded into the free list, fewer first
 * waiting for every copy in flight, evicting the elements of the slots handed back and taking them off the list, the
 * card's `tier` told (▶ `nn__expert__lent`); with none, how many are in use now. */
static sys__heap_node nn_abi__element_cache__borrowed_in_use(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc < 1u || argc > 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || (argc >= 2u && argv[1].dtype != SYS__KIND__VALUE_INT)
     || (argc == 3u && !sys__heap_node__carries_reference(argv[2].dtype)))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t type = argv[0].args[0], binding = argc == 3u ? argv[2].args[0] : 0ull;
    if (argc >= 2u && !nn__expert__lent(ctx->family, type, argv[1].args[0], binding))
        return sys__engine__abi__error(NN__EXPERT__FAULT_LEND);
    sys__heap_node answer = sys__heap_node__nothing();
    answer.dtype = SYS__KIND__VALUE_INT;
    answer.args[0] = nn__expert__type_live(type) - nn__expert__type_slots(type);
    return answer;
}
SYS__ENGINE__ABI__ENTRY(nn_abi__element_cache__borrowed_in_use)

/* ── ⭐ THE CPUS' EXPERTS REGISTERED WITH A CARD (NN-115) ────────────────────────────────────────────────────────────────
 * `(nn__expert_tier__register address:int bytes:int)` — answers int: `bytes`: RAM this process holds, `bytes` from
 * `address`, registered with the calling
 *   worker's family (▶ `nn__loader__register`) — a promotion whose runs lie in it copied by the card's copy engine
 *   straight from where it lies. Run on each card worker whose tier the RAM feeds. */
static sys__heap_node nn_abi__expert_tier__register(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || argv[1].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__loader__register(ctx->family, argv[0].args[0], argv[1].args[0]))
        return sys__engine__abi__error(NN__EXPERT__FAULT_REGISTER);
    sys__heap_node answer = sys__heap_node__nothing();
    answer.dtype = SYS__KIND__VALUE_INT;
    answer.args[0] = argv[1].args[0];
    return answer;
}
SYS__ENGINE__ABI__ENTRY(nn_abi__expert_tier__register)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_EXPERT__ABI_CUH */
