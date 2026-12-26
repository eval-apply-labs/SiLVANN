#ifndef SILVANN__PACKAGES_SYS_CPU_GARBAGE_COLLECTION__IMPL_CUH
#define SILVANN__PACKAGES_SYS_CPU_GARBAGE_COLLECTION__IMPL_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "garbage_collection__header.cuh"   /* what it fills in */
#include "heap_object__header.cuh"          /* the worklist's collect */
#include "heap__header.cuh"                 /* the publish the mode was turned on under */
#include "region.cuh"                       /* the worklist's card part: the teardowns waiting for their card's step */
#include "stack__header.cuh"                /* a deferred batch: references moved in, released with the stack */
#include "list__header.cuh"                 /* a form's arguments, extracted */
#include "../../../operating_systems/os.cuh"  /* the thread yielded while the card reaches a step */
#include <stdio.h>
#include <stdlib.h>

/* The thread's mode: the publish of the heap it was turned on under, or zero for off. A publish counts
 * from one, so zero is never a heap's. */
static __thread uint32_t sys__garbage_collection__zzprivate_manual = 0u;

static __device__ inline bool sys__garbage_collection__zzpackage_manual(void) {
    const uint32_t under = sys__garbage_collection__zzprivate_manual;
    return under != 0u && under == sys__heap__zzengine_generation();
}

static __device__ inline void sys__garbage_collection__collect(void) {
    /* ⛳ OFF WHILE IT RUNS, because collecting is releasing: a release in the mode would only put the next
     * teardown back on the worklist it is draining. */
    const uint32_t was = sys__garbage_collection__zzprivate_manual;
    sys__garbage_collection__zzprivate_manual = 0u;
    sys__heap_object__zzpackage_collect();
    sys_base__memory__zzpackage_collect_waiting();       /* and the card part: each teardown after its card's step */
    sys__garbage_collection__zzprivate_manual = was;
}

static __device__ inline bool sys__garbage_collection__manual(bool on) {
    const bool was = sys__garbage_collection__zzpackage_manual();
    /* Under no heap there is nothing to wait, and the mode stays off. */
    sys__garbage_collection__zzprivate_manual = on ? sys__heap__zzengine_generation() : 0u;
    if (was && !on) sys__heap_object__zzpackage_collect();
    if (!on) sys_base__memory__zzpackage_collect_waiting();
    return was;
}

static __device__ inline void sys__garbage_collection__zzengine_evaluation_ends(void) {
    /* ⭐ NOTHING WAITS PAST AN EVALUATION; the mode does, until the program turns it off. */
    sys__garbage_collection__collect();
}

static __device__ inline void sys__release_defer__zzpackage_thread_ends(void);
static __device__ inline void sys__garbage_collection__zzpackage_thread_ends(void) {
    sys__release_defer__zzpackage_thread_ends();
    sys__garbage_collection__zzprivate_manual = 0u;
    sys__heap_object__zzpackage_collect();
    sys_base__memory__zzpackage_collect_waiting();
}

/* ══ `sys__release_defer` (▶ the header) ══════════════════════════════════════════════════════════════════════════
 * ⚖ 2026-12-24 the architect: two slots a worker — the current list and one pending — not a ring. The adds and the swap run
 * on the worker's own thread, so neither takes a lock; the release runs there too, never from a driver's callback. */
#define SYS__RELEASE_DEFER__CUT_MOST 16384ull  /* references the current list takes before it is cut without being asked:
                                                  a thread that never asks (a Python-driven loop) holds a bounded list */

static __thread uint64_t                sys__release_defer__zzprivate_current_list = 0ull;   /* a stack, or 0 for none */
static __thread uint64_t                sys__release_defer__zzprivate_current_count = 0ull;
static __thread sys__silicon_family__id sys__release_defer__zzprivate_current_family = SYS__SILICON_FAMILY__NONE;
static __thread uint32_t                sys__release_defer__zzprivate_current_device = 0u;
static __thread uint64_t                sys__release_defer__zzprivate_pending_list = 0ull;   /* cut, waiting for its step */
static __thread sys__silicon_family__id sys__release_defer__zzprivate_pending_family = SYS__SILICON_FAMILY__NONE;
static __thread uint32_t                sys__release_defer__zzprivate_pending_device = 0u;
static __thread uint64_t                sys__release_defer__zzprivate_pending_step = 0ull;
static __thread uint32_t                sys__release_defer__zzprivate_generation = 0u;   /* the heap's publish they belong to */
static __thread uint32_t*               sys__release_defer__zzprivate_word = 0;          /* the family's queued word, this thread's */
static __thread sys__silicon_family__id sys__release_defer__zzprivate_word_family = SYS__SILICON_FAMILY__NONE;

/* The thread's lists, forgotten where the heap they were made in is gone. */
static __device__ inline void sys__release_defer__zzprivate_current(void) {
    if (sys__release_defer__zzprivate_generation == sys__heap__zzengine_generation()) return;
    sys__release_defer__zzprivate_current_list = 0ull;
    sys__release_defer__zzprivate_current_count = 0ull;
    sys__release_defer__zzprivate_pending_list = 0ull;
    sys__release_defer__zzprivate_generation = sys__heap__zzengine_generation();
}

static __device__ inline uint32_t* sys__release_defer__zzpackage_queued_word(sys__silicon_family__id family) {
    if (family == SYS__SILICON_FAMILY__NONE) return 0;
    /* ⛳ ASKED ONCE A THREAD AND FAMILY: the word is the family's thread-local, and a family's library stays loaded */
    if (sys__release_defer__zzprivate_word_family != family) {
        sys__release_defer__zzprivate_word = sys__device__queued_word(family);
        sys__release_defer__zzprivate_word_family = family;
    }
    return sys__release_defer__zzprivate_word;
}

static __device__ inline uint64_t* sys__release_defer__zzpackage_list(void) {
    sys__release_defer__zzprivate_current();
    return &sys__release_defer__zzprivate_current_list;
}

static __device__ inline uint32_t sys__release_defer__zzpackage_call_starts(uint32_t* queued) {
    if (queued == 0) return 0u;
    const uint32_t enclosing = *queued;
    *queued = 0u;
    return enclosing;
}

/* The bound card waited for until it has passed what is queued on it: a step marked and waited for, or, a family that marks
 * none, the card idle. */
static __device__ inline void sys__release_defer__zzprivate_wait_card(sys__silicon_family__id family) {
    uint64_t step = 0ull;
    if (sys__step__mark(family, &step)) (void)sys__step__wait(family, step);
    else (void)sys__device__idle(family);
}

static __device__ inline bool sys__release_defer__zzpackage_call_ends(const sys__engine__ctx* ctx, uint32_t enclosing,
                                                                      uint64_t form, const sys__heap_node* answer) {
    uint32_t* const queued = ctx->queued;
    if (queued == 0) return false;
    const bool launched = *queued != 0u;
    *queued = enclosing;
    if (!launched) return false;                                       /* nothing queued: the holds go as always */
    if (ctx->release_defer == 0) {                                     /* queued, no list: the card waited for */
        sys__release_defer__zzprivate_wait_card(ctx->family);
        return false;
    }
    return sys__release_defer__add_to_queue(form, answer);
}

static __device__ inline uint32_t sys__release_defer__zzpackage_form_starts(void) {
    const sys__engine__ctx* ctx = sys__engine__ctx_current();
    return ctx == 0 ? 0u : sys__release_defer__zzpackage_call_starts(sys__release_defer__zzpackage_queued_word(ctx->family));
}

static __device__ inline void sys__release_defer__zzpackage_form_ends(uint32_t enclosing) {
    const sys__engine__ctx* ctx = sys__engine__ctx_current();
    if (ctx == 0) return;
    uint32_t* const queued = sys__release_defer__zzpackage_queued_word(ctx->family);
    if (queued == 0) return;
    const bool launched = *queued != 0u;
    *queued = enclosing;
    if (launched) sys__release_defer__zzprivate_wait_card(ctx->family);
}

/* One reference moved onto the current list — its hold the list's now. */
static __device__ inline void sys__release_defer__zzprivate_move_in(const sys__heap_node* value) {
    sys__stack__transfer(&sys__release_defer__zzprivate_current_list, value);
    sys__release_defer__zzprivate_current_count += 1ull;
}

static __device__ inline bool sys__release_defer__add_to_queue(uint64_t form, const sys__heap_node* answer) {
    sys__release_defer__zzprivate_current();
    if (sys__release_defer__zzprivate_current_list == 0ull) {
        const sys__engine__ctx* ctx = sys__engine__ctx_current();
        sys__release_defer__zzprivate_current_family = ctx == 0 ? SYS__SILICON_FAMILY__NONE : ctx->family;
        sys__release_defer__zzprivate_current_device = ctx == 0 ? 0u : ctx->device;
    }
    /* ⛳ FROM THE END, so no extraction shifts the ones before it; a value that holds nothing is left to the form */
    for (uint64_t at = sys__sublist__length(form); at > 1ull; --at) {
        const sys__heap_node cell = sys__sublist__nth(form, at - 1ull);
        if (!sys__heap_node__carries_reference(cell.dtype)) continue;
        const sys__heap_node moved = sys__sublist__extract(form, at - 1ull);     /* the form's hold, ours now */
        sys__release_defer__zzprivate_move_in(&moved);
    }
    const bool moved = answer != 0 && sys__heap_node__carries_reference(answer->dtype);
    if (moved) sys__release_defer__zzprivate_move_in(answer);                   /* the verb's own hold on its answer */
    if (sys__release_defer__zzprivate_current_count >= SYS__RELEASE_DEFER__CUT_MOST) (void)sys__release_defer__release_queue();
    return moved;
}

/* The pending list released once its card has reached its step — waited for in a loop that yields the thread, never
 * stopping the card. True where there was one. */
static __device__ inline bool sys__release_defer__zzprivate_release_pending(void) {
    const uint64_t list = sys__release_defer__zzprivate_pending_list;
    if (list == 0ull) return false;
    const sys__silicon_family__id family = sys__release_defer__zzprivate_pending_family;
    const uint32_t device = sys__release_defer__zzprivate_pending_device;
    const uint32_t was = sys__device__bound(family);
    if (was != device) (void)sys__device__bind(family, device);
    for (;;) {
        uint64_t reached = 0ull;
        if (!sys__step__completed(family, &reached)) { (void)sys__step__wait(family, sys__release_defer__zzprivate_pending_step); break; }
        if (reached >= sys__release_defer__zzprivate_pending_step) break;
        sys_os__thread__yield();
    }
    if (was != device && was != 0xFFFFFFFFu) (void)sys__device__bind(family, was);
    sys__release_defer__zzprivate_pending_list = 0ull;
    /* ⭐ ONE RELEASE (⚖ 2026-12-24, item 9): the counts cascade — the list goes, its references' counts drop, an operand
     *   whose count reaches 0 goes — through the release's own worklist, a loop and never a recursion (▶
     *   `sys__heap_object__release`); no walk of its own here */
    (void)sys__heap_object__release(list);
    return true;
}

/* The current list moved into the pending slot under a step newly marked on its card, a fresh list current — or, a family
 * that marks none, released after its card is idle. True where there was one. The pending slot must be empty. */
static __device__ inline bool sys__release_defer__zzprivate_cut(void) {
    const uint64_t list = sys__release_defer__zzprivate_current_list;
    if (list == 0ull) return false;
    sys__release_defer__zzprivate_current_list = 0ull;
    sys__release_defer__zzprivate_current_count = 0ull;
    const sys__silicon_family__id family = sys__release_defer__zzprivate_current_family;
    const uint32_t device = sys__release_defer__zzprivate_current_device;
    uint64_t step = 0ull;
    const uint32_t was = sys__device__bound(family);
    if (was != device) (void)sys__device__bind(family, device);
    const bool marked = family != SYS__SILICON_FAMILY__NONE && sys__step__mark(family, &step);
    if (!marked && family != SYS__SILICON_FAMILY__NONE) (void)sys__device__idle(family);
    if (was != device && was != 0xFFFFFFFFu) (void)sys__device__bind(family, was);
    if (!marked) {
        (void)sys__heap_object__release(list);
        return true;
    }
    sys__release_defer__zzprivate_pending_list = list;
    sys__release_defer__zzprivate_pending_family = family;
    sys__release_defer__zzprivate_pending_device = device;
    sys__release_defer__zzprivate_pending_step = step;
    return true;
}

static __device__ inline uint64_t sys__release_defer__release_queue(void) {
    sys__release_defer__zzprivate_current();
    const uint64_t taken = sys__release_defer__zzprivate_current_count;
    (void)sys__release_defer__zzprivate_release_pending();
    (void)sys__release_defer__zzprivate_cut();
    return taken;
}

static __device__ inline bool sys__release_defer__settle_oldest(void) {
    sys__release_defer__zzprivate_current();
    if (sys__release_defer__zzprivate_pending_list == 0ull) {
        if (!sys__release_defer__zzprivate_cut()) return false;
        if (sys__release_defer__zzprivate_pending_list == 0ull) return true;   /* a family with no steps: released */
    }
    return sys__release_defer__zzprivate_release_pending();
}

static __device__ inline void sys__release_defer__zzpackage_thread_ends(void) {
    if (sys__release_defer__zzprivate_generation != sys__heap__zzengine_generation()) return;
    (void)sys__release_defer__zzprivate_release_pending();
    (void)sys__release_defer__zzprivate_cut();
    (void)sys__release_defer__zzprivate_release_pending();
}

#endif /* SILVANN__PACKAGES_SYS_CPU_GARBAGE_COLLECTION__IMPL_CUH */
