#ifndef SILVANN__PACKAGES_SYS_CPU_REGION_CUH
#define SILVANN__PACKAGES_SYS_CPU_REGION_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdlib.h>
#include <string.h>                          /* a mapped region zeroed, a family's name compared */
#include "fault__header.cuh"                 /* how a refusal is said */
#include "heap_node__header.cuh"             /* the node a value is */
#include "heap_object__header.cuh"           /* holds, references, and asking what kind a reference names */
#include "heap__header.cuh"                  /* where one is carved */
#include "stack__header.cuh"                 /* how a dying child hands over its parent */
#include "silicon/silicon_family.cuh"        /* a family's name, and its doors: a card's memory, its registering, its wait */
#include "silicon/file.cuh"                  /* an open file's descriptor, from its handle */
#include "file_handles.cuh"                  /* whether a program's handle is one an open answered */
#include "silicon/region_memory.cuh"         /* the memory itself: reserved, committed, placed, mapped, given back */
#include "../contracts/objects/memory.cuh"   /* a region's layout, its classes, its options and the fault words */
#include "../contracts/objects/opcodes.cuh"  /* a word handed what it does not take */
#include "../contracts/objects/file.cuh"     /* a file that would not read */

/* ══ REGIONS — THE BUDGET, THE RESERVATIONS, THE CARVES (▶ `contracts/objects/memory.cuh`) ═══════════════════════════════
 * ⭐ THE BUDGET IS THE START'S, BOUND ONCE AT THE BOOT: `sys__memory__host_ram_<node>__bytes` and `sys__memory__card_<card>__bytes`
 * in `boot_commands`, read by sys's host init (▶ `package__impl.cuh`), one figure a class and a worker. A reservation is charged to its class and
 * worker before its memory is asked of the system, under one lock, and the charge goes back when the region goes. What a
 * reservation can still take — `sys__memory__available` — is the budget less what is charged.
 * ⭐ EVERY MAPPING IS ON ONE LIST, so the machine's teardown gives back what a program left (a region its heap still
 * names when the heap goes): a machine booted again in the same process starts with its whole budget.
 * ⭐ RELEASING A HOST REGION WAITS FOR NOTHING, AND THAT IS A PROPERTY OF THE PROCESSORS' FAMILIES, NOT AN OMISSION: their
 * launches are synchronous (x86_avx2's and arm_base's pools return when every block is done, ▶ `pool.cuh`), and a verb's
 * operands are held by its form until it answers — so the last hold on a region cannot go while a launch reads it.
 * `REASONED` from the pools' launch and the form's holds.
 * ⭐⭐ A CARD LAUNCHES ASYNCHRONOUSLY, SO A CARD'S REGION — AND A HOST REGION REGISTERED WITH A CARD — IS TAKEN APART LATE,
 * BY THE GARBAGE COLLECTION (v4 part 3 M4; ⚖ 2026-12-23 *"at this point this is the manual garbage collection, we already
 * have that option in the language"*): a verb's form holds its operands only until the launch is queued, so the region's
 * last hold may go while a launch over it waits on the card. Its teardown marks a STEP on the card (`sys__step__mark`: an
 * event on each of the card's queues after what they hold) and waits on the thread's worklist under it — the card part of
 * the garbage collection's worklist (▶ `garbage_collection__header.cuh`), its memory and its charge kept; it is finished —
 * the pieces given back, the pages unregistered, the charge refunded — once the card is past that step. What finishes it:
 * the collection — `sys__garbage_collection__collect`, the manual mode turned off and an evaluation's end — which waits
 * for its step; and the budget's asks — each `available`, reservation and registration — which finish what the card has
 * passed without waiting (`sys__step__completed`); a reservation that does not fit while teardowns wait waits for the
 * oldest step and finishes it, and again, before it refuses (MENR) — chaining far slows the queueing, it does not fail.
 * In either mode: in the manual mode the region waits on the worklist as every object does until it is collected, and its
 * teardown then waits on the card part; in the automatic mode its teardown comes at its last release and waits on the
 * card part from there. A registered region over a program's host region keeps its parent's hold while it waits, so the
 * host's pages stay mapped until the card is past them. A family with no steps — or a runtime that refuses its mark — waits
 * for the whole card at the teardown (`sys__device__idle`).
 * ⛳ WHY THE REGION'S RECORD AND NOT EVERY VERB'S OPERANDS: the memory is the one thing whose release a queued launch can
 * outrun — a heap node that names it (a view, a table) holds the region, and the region's memory is what goes late — so
 * the step is marked once a region's last hold goes, not once a verb returns: the decode pays nothing (▶ the record of M4,
 * Step B). ▶ test/src_memory_regions.py ⑨. */

/* One mapping on the list: what the system gave, and what was charged for it. */
typedef struct sys_base__region_record {
    sys_base__region_mapping        mapping;
    uint64_t                        charged;     /* the bytes charged to the budget, 0 for a file's map */
    uint64_t                        nodes;       /* the nodes an interleaved reservation was charged across, a bit
                                                    each; 0 for one charged to its worker alone */
    unsigned                        memory_class;
    unsigned                        worker;
    bool                            locked;
    sys__silicon_family__id         family;          /* a card's memory, a registered region: whose doors made it   */
    uint64_t                        piece_bytes;     /* a card's memory: each piece's bytes but the last's           */
    uint32_t                        piece_count;
    uint64_t*                       pieces;          /* ...and each piece as its family addresses it                 */
    char*                           registered_host; /* a registered region: the host pages registered with the card */
    uint64_t                        registered_card; /* ...and where the card sees their first byte                 */
    bool                            allocated;       /* ...the family's own mapped allocation, freed at the end, not
                                                        a host region's pages unregistered                           */
    uint64_t                        step;            /* waiting on a worklist: the card's step it is finished past  */
    uint64_t                        parent_hold;     /* ...and the host region a registration keeps until then      */
    struct sys_base__region_record* waiting_next;    /* ...and the next waiting on the same thread's worklist       */
    struct sys_base__region_record* next;
    struct sys_base__region_record* previous;
} sys_base__region_record;

static uint64_t                 sys_base__memory__zzprivate_budget[SYS__MEMORY__CLASSES][SYS__MEMORY__WORKERS_MAX];
static uint64_t                 sys_base__memory__zzprivate_charged[SYS__MEMORY__CLASSES][SYS__MEMORY__WORKERS_MAX];
static sys_base__region_record* sys_base__memory__zzprivate_records = 0;
static sys_os__lock             sys_base__memory__zzprivate_lock = SYS_OS__LOCK_INIT;
/* ⭐ THE CARD PART OF A THREAD'S WORKLIST: the records whose teardown waits for their card's step, the oldest first — the
 * thread's, as the garbage collection's worklist is, so it is drained with no lock. Its records stay on the list above, so
 * the machine's teardown finds them; the machine's teardown counts a stand-down, and a thread's part made before the last
 * one names records given back then, and is forgotten. */
static __thread sys_base__region_record* sys_base__memory__zzprivate_waiting = 0;
static __thread uint64_t                 sys_base__memory__zzprivate_waiting_stand = 0ull;
static uint64_t                          sys_base__memory__zzprivate_stand = 1ull;   /* stand-downs, plus one */

/* Whether a family computes on this machine's processors, so a host region's address is its own: the host's family and
 * the x86 and Arm families. A card's family reads a host region only once the region is registered with it (R2). Asked
 * of a family's name once and remembered. */
static __device__ inline bool sys_base__memory__processors(sys__silicon_family__id family) {
    static uint8_t known[SYS__SILICON_FAMILY__SLOTS];            /* 0 not asked yet, 1 the processors', 2 a card's */
    if (family >= SYS__SILICON_FAMILY__SLOTS) return false;
    if (known[family] == 0u) {
        const char* name = sys__silicon_family__spelling(family);
        const bool processors = name != 0 && (strcmp(name, "host") == 0 || strncmp(name, "x86_", 4) == 0
                                              || strncmp(name, "arm_", 4) == 0);
        known[family] = processors ? 1u : 2u;
    }
    return known[family] == 1u;
}

/* ── THE BUDGET ───────────────────────────────────────────────────────────────────────────────────────────────────── */

/* The budget a class and a worker are bound to, set by the boot. */
static inline void sys_base__memory__zzpackage_budget(unsigned memory_class, unsigned worker, uint64_t bytes) {
    if (memory_class >= SYS__MEMORY__CLASSES || worker >= SYS__MEMORY__WORKERS_MAX) return;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    sys_base__memory__zzprivate_budget[memory_class][worker] = bytes;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
}

/* ⭐ THE BOOT'S ROOM CHARGED TO ITS CARD (v4 part 3, M4): what the packages' host inits took on a card worker's device —
 * nn's span, its pools and its arena — charged to that card's budget once they have taken it, so a program's
 * reservations after it are bounded by what is truly left (the start measured the card free before the boot took
 * anything). A processors' family's worker takes nothing of a card's. Never refunded: the budget is cleared with the
 * machine. */
static inline void sys_base__memory__charge_boot(sys__silicon_family__id family, unsigned card, uint64_t bytes) {
    if (family == SYS__SILICON_FAMILY__NONE || sys_base__memory__processors(family) || card >= SYS__MEMORY__WORKERS_MAX) return;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    sys_base__memory__zzprivate_charged[SYS__MEMORY__CLASS_CARD][card] += bytes;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
}

/* The calling thread on `card` of `family` for what follows: the device it was on, put back by `zzprivate_unbind`. */
static __device__ inline uint32_t sys_base__memory__zzprivate_bind(sys__silicon_family__id family, uint32_t card) {
    const uint32_t was = sys__device__bound(family);
    if (was != card) (void)sys__device__bind(family, card);
    return was;
}
static __device__ inline void sys_base__memory__zzprivate_unbind(sys__silicon_family__id family, uint32_t card, uint32_t was) {
    if (was != card && was != 0xFFFFFFFFu) (void)sys__device__bind(family, was);
}

/* ⭐ WHAT A RECORD TOOK, GIVEN BACK: a reservation's or a file's map unmapped; a card's pieces freed, and a registration
 * given up, each once the card has finished what was queued on it (▶ "A CARD LAUNCHES ASYNCHRONOUSLY", above). */
static __device__ inline bool sys_base__region__zzprivate_on_card(const sys_base__region_record* record) {
    return record->memory_class == SYS__MEMORY__CLASS_CARD || record->memory_class == SYS__MEMORY__CLASS_REGISTERED;
}
static __device__ inline void sys_base__region__zzprivate_give_back_after(sys_base__region_record* record, bool reached) {
    if (sys_base__region__zzprivate_on_card(record)) {
        const uint32_t was = sys_base__memory__zzprivate_bind(record->family, record->worker);
        if (!reached) (void)sys__device__idle(record->family);
        if (record->memory_class == SYS__MEMORY__CLASS_CARD)
            for (uint32_t i = 0u; i < record->piece_count; ++i) sys__memory__free(record->family, (void*)(uintptr_t)record->pieces[i]);
        else if (record->allocated)
            sys__host_ram__free(record->family, record->registered_host);
        else
            sys__host_ram__unregister(record->family, record->registered_host);
        sys_base__memory__zzprivate_unbind(record->family, record->worker, was);
        free(record->pieces);
        record->pieces = 0;
        return;
    }
    sys_base__region__unmap(&record->mapping);
}
static __device__ inline void sys_base__region__zzprivate_give_back(sys_base__region_record* record) {
    sys_base__region__zzprivate_give_back_after(record, false);
}

/* The machine down: every mapping still on the list given back — a teardown waiting on a worklist with them, its card
 * waited for (a parent's hold is the heap's, going with it) — every budget and charge cleared, and every thread's waiting
 * part forgotten. */
static inline void sys_base__memory__zzpackage_stand_down(void) {
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    sys_base__region_record* record = sys_base__memory__zzprivate_records;
    sys_base__memory__zzprivate_records = 0;
    ++sys_base__memory__zzprivate_stand;
    for (unsigned c = 0u; c < SYS__MEMORY__CLASSES; ++c)
        for (unsigned w = 0u; w < SYS__MEMORY__WORKERS_MAX; ++w) {
            sys_base__memory__zzprivate_budget[c][w] = 0ull;
            sys_base__memory__zzprivate_charged[c][w] = 0ull;
        }
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    /* ⛳ A REGION THE HEAP STILL NAMES FINDS NO RECORD AFTER THIS: its release — if one comes — looks its record up on the
     *   list (`zzprivate_listed`) and gives nothing back twice. */
    while (record != 0) {
        sys_base__region_record* next = record->next;
        sys_base__region__zzprivate_give_back(record);
        free(record);
        record = next;
    }
}

/* Whether a class has budgets at all: the host's RAM and a card's memory. A file's map takes none (its pages are the file's,
 * which the system can drop and read again), nor does a registered region (its pages are a host region's, charged there). */
static __device__ inline bool sys_base__memory__budgeted(unsigned memory_class) {
    return memory_class == SYS__MEMORY__CLASS_HOST_RAM || memory_class == SYS__MEMORY__CLASS_CARD;
}

static __device__ inline bool sys_base__memory__zzprivate_drain(bool wait_all, bool wait_oldest);

/* What a reservation of `memory_class` on `worker` can still take: 0, or the refusal — a class or worker this build has
 * no budget for (MECL). */
static __device__ inline uint64_t sys_base__memory__available(unsigned memory_class, unsigned worker, uint64_t* bytes) {
    if (!sys_base__memory__budgeted(memory_class) || worker >= SYS__MEMORY__WORKERS_MAX) return SYS__MEMORY__FAULT_CLASS;
    (void)sys_base__memory__zzprivate_drain(false, false);
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    const uint64_t budget = sys_base__memory__zzprivate_budget[memory_class][worker];
    const uint64_t charged = sys_base__memory__zzprivate_charged[memory_class][worker];
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    *bytes = budget > charged ? budget - charged : 0ull;
    return 0ull;
}

/* ⭐ WHAT EACH WORKER IS CHARGED FOR `bytes` (whole pages): a reservation bound to its worker's node, all of them there; an
 * interleaved one, each node of `nodes` its share of the pages the system spreads round-robin over them — the pages over
 * the nodes, the remainder a page each to the first nodes (⚖ 2026-12-23, the starting sheet §8.3). The release refunds
 * the same shares, so a node's `sys__memory__available` comes back to what it was. */
static __device__ inline void sys_base__memory__zzprivate_shares(uint64_t bytes, unsigned worker, uint64_t nodes,
                                                                uint64_t shares[SYS__MEMORY__WORKERS_MAX]) {
    for (unsigned w = 0u; w < SYS__MEMORY__WORKERS_MAX; ++w) shares[w] = 0ull;
    if (nodes == 0ull) { shares[worker] = bytes; return; }
    const uint64_t page = (uint64_t)sys_os__memory__page_bytes();
    unsigned count = 0u;
    for (unsigned w = 0u; w < SYS__MEMORY__WORKERS_MAX; ++w) count += (unsigned)((nodes >> w) & 1ull);
    const uint64_t pages = bytes / page;
    unsigned rank = 0u;
    for (unsigned w = 0u; w < SYS__MEMORY__WORKERS_MAX; ++w) {
        if (((nodes >> w) & 1ull) == 0ull) continue;
        shares[w] = (pages / count + (rank < pages % count ? 1ull : 0ull)) * page;
        ++rank;
    }
}

/* Each worker's share charged to the class when every one fits its budget, all or none: false where one does not. */
static __device__ inline bool sys_base__memory__zzprivate_charge(unsigned memory_class,
                                                                const uint64_t shares[SYS__MEMORY__WORKERS_MAX]) {
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    bool fits = true;
    for (unsigned w = 0u; fits && w < SYS__MEMORY__WORKERS_MAX; ++w) {
        const uint64_t budget = sys_base__memory__zzprivate_budget[memory_class][w];
        const uint64_t charged = sys_base__memory__zzprivate_charged[memory_class][w];
        fits = shares[w] == 0ull || (charged <= budget && shares[w] <= budget - charged);
    }
    for (unsigned w = 0u; fits && w < SYS__MEMORY__WORKERS_MAX; ++w)
        sys_base__memory__zzprivate_charged[memory_class][w] += shares[w];
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    return fits;
}

static __device__ inline void sys_base__memory__zzprivate_refund(unsigned memory_class,
                                                                const uint64_t shares[SYS__MEMORY__WORKERS_MAX]) {
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    for (unsigned w = 0u; w < SYS__MEMORY__WORKERS_MAX; ++w) {
        uint64_t* charged = &sys_base__memory__zzprivate_charged[memory_class][w];
        *charged = *charged >= shares[w] ? *charged - shares[w] : 0ull;
    }
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
}

/* The nodes with a budget for the host's RAM, a bit each: where an interleaved reservation spreads its pages. */
static __device__ inline uint64_t sys_base__memory__zzprivate_nodes(void) {
    uint64_t nodes = 0ull;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    for (unsigned w = 0u; w < SYS__MEMORY__WORKERS_MAX; ++w)
        if (sys_base__memory__zzprivate_budget[SYS__MEMORY__CLASS_HOST_RAM][w] != 0ull) nodes |= 1ull << w;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    return nodes;
}

/* ── THE NODE ─────────────────────────────────────────────────────────────────────────────────────────────────────── */

/* Whether `region` names a region. */
static __device__ inline bool sys_base__region__is(uint64_t region) {
    if (!sys__heap_object__zzpackage_addressable(region)) return false;
    return sys__heap_object__is_type_from_head(sys__heap_node__zzpackage_head(region), SYS__KIND__MEMORY);
}

/* Its span: where it starts and how many bytes. For sys's and nn's C alone — never answered to a program. */
static __device__ inline void sys_base__region__span(uint64_t region, uint64_t* at, uint64_t* bytes) {
    const sys__heap_node* body = sys__heap__object_full_address(region);
    *at = body->args[SYS__MEMORY__BASE];
    *bytes = body->args[SYS__MEMORY__EXTENT];
}

static __device__ inline sys_base__region_record* sys_base__region__zzprivate_listed(uint64_t number);

/* ⭐ THE BOUNDS CHECK — whether `bytes` from `at` lie inside the region: compared as lengths, never as a computed end, so
 * an address that has wrapped is not read as inside. A card's region of several pieces is one span only within its first
 * piece — its others are reached through a carve (▶ `sys_base__memory__carve`) — so its own span is that piece. */
static __device__ inline bool sys_base__region__holds(uint64_t region, uint64_t at, uint64_t bytes) {
    uint64_t base = 0ull, extent = 0ull;
    sys_base__region__span(region, &base, &extent);
    const sys__heap_node* body = sys__heap__object_full_address(region);
    if (SYS__MEMORY__CLASS_OF(body->args[SYS__MEMORY__TRAITS]) == SYS__MEMORY__CLASS_CARD && body->args[SYS__MEMORY__RECORD] != 0ull) {
        const sys_base__region_record* record = sys_base__region__zzprivate_listed(body->args[SYS__MEMORY__RECORD]);
        if (record == 0) return false;                                  /* given back at the machine's teardown */
        if (record->piece_count > 1u && record->piece_bytes < extent) extent = record->piece_bytes;
    }
    return at >= base && at - base <= extent && bytes <= extent - (at - base);
}

/* ⭐ WHETHER THE WORKER COMPUTING NOW REACHES THE REGION: a host region or a file's map, the processors' families alone; a
 * card's memory and a registered region, the family that made it on the card it was made for — `device` the worker's
 * device in its family — and nothing else: a card's address means nothing on another card or the host's threads. */
static __device__ inline bool sys_base__region__reachable(uint64_t region, sys__silicon_family__id family, unsigned device) {
    const uint64_t traits = sys__heap__object_full_address(region)->args[SYS__MEMORY__TRAITS];
    const unsigned memory_class = (unsigned)SYS__MEMORY__CLASS_OF(traits);
    if (memory_class == SYS__MEMORY__CLASS_HOST_RAM || memory_class == SYS__MEMORY__CLASS_FILE)
        return family == SYS__SILICON_FAMILY__NONE || sys_base__memory__processors(family);
    if (memory_class == SYS__MEMORY__CLASS_CARD || memory_class == SYS__MEMORY__CLASS_REGISTERED)
        return family != SYS__SILICON_FAMILY__NONE && (uint64_t)family == SYS__MEMORY__FAMILY_OF(traits)
            && (uint64_t)device == SYS__MEMORY__WORKER_OF(traits);
    return false;
}

/* A new region's node, its body written whole, or 0 where the heap had no room (it raised). */
static __device__ inline uint64_t sys_base__region__zzprivate_make(uint64_t base, uint64_t bytes, uint64_t parent,
                                                                   uint64_t owner, uint64_t traits,
                                                                   sys_base__region_record* record) {
    sys__heap_node* head = sys__heap__make(SYS__KIND__MEMORY);
    if (head == 0) return 0ull;
    head[1] = sys__heap_node__nothing();
    head[1].dtype = SYS__KIND__VALUE_INT; head[1].num_args = 0u; head[1].op_code = 0ull;
    head[1].args[SYS__MEMORY__BASE]   = base;
    head[1].args[SYS__MEMORY__EXTENT]  = bytes;
    head[1].args[SYS__MEMORY__PARENT] = parent;
    head[1].args[SYS__MEMORY__OWNER]  = owner;
    head[1].args[SYS__MEMORY__TRAITS] = traits;
    head[1].args[SYS__MEMORY__RECORD] = (uint64_t)(uintptr_t)record;
    head[2] = sys__heap_node__nothing();
    head[2].dtype = SYS__KIND__VALUE_INT; head[2].num_args = 0u; head[2].op_code = 0ull;
    head[2].args[SYS__MEMORY__CURSOR] = 0ull;
    return sys__heap__offset(head + 1);
}

/* A mapping put on the list, or false where the host had no room for its record (the mapping is the caller's then). */
static __device__ inline sys_base__region_record* sys_base__region__zzprivate_record(const sys_base__region_mapping* mapping,
                                                                                    uint64_t charged, uint64_t nodes,
                                                                                    unsigned memory_class, unsigned worker) {
    sys_base__region_record* record = (sys_base__region_record*)malloc(sizeof *record);
    if (record == 0) return 0;
    record->mapping = *mapping;
    record->charged = charged;
    record->nodes = nodes;
    record->memory_class = memory_class;
    record->worker = worker;
    record->locked = false;
    record->family = SYS__SILICON_FAMILY__NONE;
    record->piece_bytes = 0ull;
    record->piece_count = 0u;
    record->pieces = 0;
    record->registered_host = 0;
    record->registered_card = 0ull;
    record->allocated = false;
    record->previous = 0;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    record->next = sys_base__memory__zzprivate_records;
    if (record->next != 0) record->next->previous = record;
    sys_base__memory__zzprivate_records = record;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    return record;
}

/* The record a region's node names, while it is on the list: 0 for a child, and for one the machine's teardown gave back
 * already. The node keeps the record's number and the list is searched for it, so a number is never made a pointer. */
static __device__ inline sys_base__region_record* sys_base__region__zzprivate_listed(uint64_t number) {
    if (number == 0ull) return 0;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    sys_base__region_record* record = sys_base__memory__zzprivate_records;
    while (record != 0 && (uint64_t)(uintptr_t)record != number) record = record->next;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    return record;
}

/* A record taken off the list. */
static __device__ inline void sys_base__region__zzprivate_unlist(sys_base__region_record* record) {
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    if (record->previous != 0) record->previous->next = record->next;
    else sys_base__memory__zzprivate_records = record->next;
    if (record->next != 0) record->next->previous = record->previous;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
}

/* A record off the list freed: its memory given back — after the card's wait unless its step is `reached` — its charge
 * refunded, the record freed. Answers the host region it kept (0 for none), the caller's to let go: a region's release
 * hands its holds over and never releases from inside itself (▶ the drain, which releases it). */
static __device__ inline uint64_t sys_base__region__zzprivate_finish(sys_base__region_record* record, bool reached) {
    const uint64_t kept = record->parent_hold;
    sys_base__region__zzprivate_give_back_after(record, reached);
    if (record->charged != 0ull) {
        /* a registered region charged anything is RAM the card's family allocated: the host's RAM paid for it */
        const unsigned charged_class = record->memory_class == SYS__MEMORY__CLASS_REGISTERED ? SYS__MEMORY__CLASS_HOST_RAM
                                                                                             : record->memory_class;
        uint64_t shares[SYS__MEMORY__WORKERS_MAX];
        sys_base__memory__zzprivate_shares(record->charged, record->worker, record->nodes, shares);
        sys_base__memory__zzprivate_refund(charged_class, shares);
    }
    free(record);
    return kept;
}

/* A record taken off the list, its mapping given back, its charge refunded, the record freed. It keeps no host region:
 * only a record waiting on a worklist does. */
static __device__ inline void sys_base__region__zzprivate_drop(sys_base__region_record* record) {
    sys_base__region__zzprivate_unlist(record);
    (void)sys_base__region__zzprivate_finish(record, false);
}

/* ⭐ A CARD'S TEARDOWN WAITS ON THE WORKLIST: a card's record marked with a step on its card and put at the end of the card
 * part of this thread's worklist — true; false where the family has no steps, and the record is then the caller's to drop. */
static __device__ inline bool sys_base__region__zzprivate_wait(sys_base__region_record* record) {
    if (!sys_base__region__zzprivate_on_card(record)) return false;
    const uint32_t was = sys_base__memory__zzprivate_bind(record->family, record->worker);
    const bool marked = sys__step__mark(record->family, &record->step);
    sys_base__memory__zzprivate_unbind(record->family, record->worker, was);
    if (!marked) return false;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    const uint64_t stand = sys_base__memory__zzprivate_stand;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    if (sys_base__memory__zzprivate_waiting_stand != stand) {
        sys_base__memory__zzprivate_waiting = 0;                         /* its records went with the last stand-down */
        sys_base__memory__zzprivate_waiting_stand = stand;
    }
    record->waiting_next = 0;
    sys_base__region_record** end = &sys_base__memory__zzprivate_waiting;
    while (*end != 0) end = &(*end)->waiting_next;
    *end = record;
    return true;
}

/* The card part of this thread's worklist, or none where it was made before the machine's last stand-down. */
static __device__ inline sys_base__region_record* sys_base__memory__zzprivate_waiting_kept(void) {
    if (sys_base__memory__zzprivate_waiting == 0) return 0;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    const bool current = sys_base__memory__zzprivate_waiting_stand == sys_base__memory__zzprivate_stand;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    if (!current) sys_base__memory__zzprivate_waiting = 0;
    return sys_base__memory__zzprivate_waiting;
}

/* ⭐ THE CARD PART DRAINED: every record whose step its card has reached finished — with `wait_all`, every record's step
 * waited for (the collection); with `wait_oldest`, the oldest's (back-pressure). True where one was finished. The part is
 * taken whole and what is not finished put back before what was added meanwhile — a host region let go as a record
 * finishes may tear down another — so the oldest stays first. */
static __device__ inline bool sys_base__memory__zzprivate_drain(bool wait_all, bool wait_oldest) {
    sys_base__region_record* list = sys_base__memory__zzprivate_waiting_kept();
    if (list == 0) return false;
    sys_base__memory__zzprivate_waiting = 0;
    bool freed = false;
    sys_base__region_record* kept = 0;
    sys_base__region_record** kept_end = &kept;
    for (bool first = true; list != 0; first = false) {
        sys_base__region_record* record = list;
        list = record->waiting_next;
        uint64_t reached = 0ull;
        const uint32_t was = sys_base__memory__zzprivate_bind(record->family, record->worker);
        if (wait_all || (first && wait_oldest)) (void)sys__step__wait(record->family, record->step);
        const bool asked = sys__step__completed(record->family, &reached);
        sys_base__memory__zzprivate_unbind(record->family, record->worker, was);
        const bool past = asked && reached >= record->step;
        if (wait_all || past) {
            /* a step the card would not answer for is waited for as the whole card (the give-back's idle) */
            sys_base__region__zzprivate_unlist(record);
            const uint64_t parent = sys_base__region__zzprivate_finish(record, past);
            if (parent != 0ull) (void)sys__heap_object__release(parent);     /* the drain runs in a verb, not a release */
            freed = true;
        } else {
            record->waiting_next = 0;
            *kept_end = record;
            kept_end = &record->waiting_next;
        }
    }
    if (kept != 0) {
        *kept_end = sys_base__memory__zzprivate_waiting;
        sys_base__memory__zzprivate_waiting = kept;
    }
    return freed;
}

/* Whether teardowns wait on the card part of this thread's worklist. */
static __device__ inline bool sys_base__memory__zzprivate_waiting_any(void) {
    return sys_base__memory__zzprivate_waiting_kept() != 0;
}

/* ⭐ THE COLLECTION'S CARD PART: every teardown waiting on this thread's worklist finished, each after its card's step —
 * what a collect, the manual mode turned off, an evaluation's end and a thread's end call after the worklist's objects are
 * taken apart (▶ `garbage_collection__impl.cuh`). A record let go meanwhile is finished in the same call. */
static __device__ inline void sys_base__memory__zzpackage_collect_waiting(void) {
    while (sys_base__memory__zzprivate_drain(true, false)) {}
}

/* ⭐ BACK-PRESSURE: each worker's share charged as `zzprivate_charge` does — and where it does not fit while teardowns wait
 * on this thread's worklist, the oldest step waited for and finished, and the charge asked again, until it fits or nothing
 * waits. */
static __device__ inline bool sys_base__memory__zzprivate_charge_late(unsigned memory_class,
                                                                     const uint64_t shares[SYS__MEMORY__WORKERS_MAX]) {
    (void)sys_base__memory__zzprivate_drain(false, false);
    while (!sys_base__memory__zzprivate_charge(memory_class, shares)) {
        /* first what waits on the worklist's card part; then a card's verbs' deferred holds, the oldest batch's
         *   (▶ `sys__release_defer`), whose release may take a region's last hold */
        if (sys_base__memory__zzprivate_waiting_any()) { (void)sys_base__memory__zzprivate_drain(false, true); continue; }
        if (!sys__release_defer__settle_oldest()) return false;
    }
    return true;
}

/* ── THE ROW METHODS ─────────────────────────────────────────────────────────────────────────────────────────────── */

/* What a dying region hands over: a child its parent's hold, onto the chain the release loop drains; a region that owns
 * its memory gives the memory back — unmapped, its charge refunded to the budget. */
static __device__ SYS__NOINLINE void sys_base__region__zzpackage_release_internal(sys__heap_node* head,
                                                                                 uint64_t* releaser_stack) {
    if (head == 0) return;
    const uint64_t parent = head[1].args[SYS__MEMORY__PARENT];
    sys_base__region_record* record = sys_base__region__zzprivate_listed(head[1].args[SYS__MEMORY__RECORD]);
    head[1] = sys__heap_node__nothing();                  /* ⛳ cleared first: a hook must not hand the same hold twice */
    head[2] = sys__heap_node__nothing();
    /* a card's record waits on the worklist (▶ "A CARD LAUNCHES ASYNCHRONOUSLY"); a registration over a host region keeps
     *   that region's hold there, so its pages stay mapped until the card is past them */
    const bool late = record != 0 && sys_base__region__zzprivate_wait(record);
    if (late && parent != 0ull && record->memory_class == SYS__MEMORY__CLASS_REGISTERED) {
        record->parent_hold = parent;
        return;
    }
    if (parent != 0ull) {
        sys__heap_node reference = sys__heap_object__reference_to(parent);
        sys__stack__transfer(releaser_stack, &reference);
    }
    if (record != 0 && !late) sys_base__region__zzprivate_drop(record);
}

/* ⭐ A REGION'S FIRST BYTE AS SYS'S C REACHES IT ON THE HOST — found from the record of the region it was carved from
 * (the first up its parents with one: a reservation, a map, a registration), never from the number its node keeps — or 0
 * where the record is gone (the machine's teardown) or the region is a card's memory, which the host does not reach. A
 * registered region's is the host's page under the card's view. */
static __device__ inline char* sys_base__region__pages(uint64_t region) {
    uint64_t root = region;
    while (sys__heap__object_full_address(root)->args[SYS__MEMORY__RECORD] == 0ull
           && sys__heap__object_full_address(root)->args[SYS__MEMORY__PARENT] != 0ull)
        root = sys__heap__object_full_address(root)->args[SYS__MEMORY__PARENT];
    sys_base__region_record* record =
        sys_base__region__zzprivate_listed(sys__heap__object_full_address(root)->args[SYS__MEMORY__RECORD]);
    if (record == 0 || record->memory_class == SYS__MEMORY__CLASS_CARD) return 0;
    const uint64_t base = sys__heap__object_full_address(region)->args[SYS__MEMORY__BASE];
    if (record->memory_class == SYS__MEMORY__CLASS_REGISTERED) return record->registered_host + (base - record->registered_card);
    return record->mapping.at + (base - (uint64_t)(uintptr_t)record->mapping.at);
}

/* Where the program sees the region's bytes, as a number for a view's host field: a host region's and a file's map's own
 * address, a registered region's host page, and 0 for a card's memory, which only its card reaches. */
static __device__ inline uint64_t sys_base__region__host_at(uint64_t region) {
    const uint64_t traits = sys__heap__object_full_address(region)->args[SYS__MEMORY__TRAITS];
    const unsigned memory_class = (unsigned)SYS__MEMORY__CLASS_OF(traits);
    if (memory_class == SYS__MEMORY__CLASS_CARD) return 0ull;
    if (memory_class == SYS__MEMORY__CLASS_REGISTERED) return (uint64_t)(uintptr_t)sys_base__region__pages(region);
    return sys__heap__object_full_address(region)->args[SYS__MEMORY__BASE];
}

/* ── THE WORDS' C ─────────────────────────────────────────────────────────────────────────────────────────────────── */

/* A record put on the list as it is. */
static __device__ inline void sys_base__region__zzprivate_list(sys_base__region_record* record) {
    record->previous = 0;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    record->next = sys_base__memory__zzprivate_records;
    if (record->next != 0) record->next->previous = record;
    sys_base__memory__zzprivate_records = record;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
}

/* A record for a card's memory or a registered region, not on the list yet: 0 where the host had no room for it. */
static __device__ inline sys_base__region_record* sys_base__region__zzprivate_card_record(unsigned memory_class, unsigned card,
                                                                                         sys__silicon_family__id family) {
    sys_base__region_record* record = (sys_base__region_record*)calloc(1u, sizeof *record);
    if (record == 0) return 0;
    record->memory_class = memory_class;
    record->worker = card;
    record->family = family;
    return record;
}

/* ⭐ A CARD'S REGION: `bytes` of card `card` of `family` — rounded up to the region's alignment, and charged so — in pieces
 * of at most the largest one allocation the card takes, each zeroed. 0 and the region in `*region`, or the refusal: a
 * family with no card memory (MECL: the processors'), or a card it has not (MECL), options a card's memory does not take
 * (OPCT), over the budget or refused by the card (MENR). */
static __device__ inline uint64_t sys_base__memory__zzprivate_reserve_card(unsigned card, uint64_t bytes, unsigned options,
                                                                          sys__silicon_family__id family, uint64_t* region) {
    if (family == SYS__SILICON_FAMILY__NONE || sys_base__memory__processors(family) || card >= sys__device__count(family))
        return SYS__MEMORY__FAULT_CLASS;
    if (options != 0u) return SYS__OPCODES__FAULT_TYPE;
    uint64_t free_bytes = 0ull, total_bytes = 0ull, piece_most = 0ull, alignment = 0ull;
    const uint32_t was = sys_base__memory__zzprivate_bind(family, card);
    const bool room = sys__memory__card_room(family, &free_bytes, &total_bytes, &piece_most, &alignment);
    sys_base__memory__zzprivate_unbind(family, card, was);
    if (!room) return SYS__MEMORY__FAULT_CLASS;
    unsigned shift = 8u;                                                /* 256 bytes, the least */
    while ((1ull << shift) < alignment && shift < 40u) ++shift;
    alignment = 1ull << shift;
    if (bytes > UINT64_MAX - alignment) return SYS__MEMORY__FAULT_NOT_RESERVED;
    const uint64_t charged = (bytes + alignment - 1ull) / alignment * alignment;
    const uint64_t piece = piece_most / alignment * alignment;
    if (piece == 0ull) return SYS__MEMORY__FAULT_NOT_RESERVED;
    const uint64_t count = (charged + piece - 1ull) / piece;
    if (count > SYS__MEMORY__PIECES_MAX) return SYS__MEMORY__FAULT_NOT_RESERVED;
    uint64_t shares[SYS__MEMORY__WORKERS_MAX];
    sys_base__memory__zzprivate_shares(charged, card, 0ull, shares);
    if (!sys_base__memory__zzprivate_charge_late(SYS__MEMORY__CLASS_CARD, shares)) return SYS__MEMORY__FAULT_NOT_RESERVED;
    sys_base__region_record* record = sys_base__region__zzprivate_card_record(SYS__MEMORY__CLASS_CARD, card, family);
    uint64_t* pieces = record != 0 ? (uint64_t*)calloc((size_t)count, sizeof *pieces) : 0;
    bool made = pieces != 0;
    const uint32_t on = sys_base__memory__zzprivate_bind(family, card);
    /* ⛳ THE REGION'S OWN FILL IS NOT THE CALL'S TO DEFER: its teardown waits for its card's step (▶ above), so the call
     *   that reserved it holds nothing for it — the queued word is put back as it was (▶ `sys__release_defer`) */
    uint32_t* const queued = sys__release_defer__zzpackage_queued_word(family);
    const uint32_t enclosing = queued != 0 ? *queued : 0u;
    uint64_t done = 0ull;
    for (; made && done < count; ++done) {
        const uint64_t piece_bytes = done + 1ull < count ? piece : charged - done * piece;
        void* at = 0;
        made = sys__memory__allocate(family, &at, (size_t)piece_bytes);
        if (made) pieces[done] = (uint64_t)(uintptr_t)at;
        made = made && sys__memory__zero(family, at, (size_t)piece_bytes);
        if (!made && at != 0) { ++done; break; }                        /* given back with the others below */
    }
    if (queued != 0) *queued = enclosing;
    if (!made) {
        for (uint64_t i = 0ull; pieces != 0 && i < done; ++i)
            if (pieces[i] != 0ull) sys__memory__free(family, (void*)(uintptr_t)pieces[i]);
    }
    sys_base__memory__zzprivate_unbind(family, card, on);
    if (!made) {
        free(pieces);
        free(record);
        sys_base__memory__zzprivate_refund(SYS__MEMORY__CLASS_CARD, shares);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    record->charged = charged;
    record->piece_bytes = piece;
    record->piece_count = (uint32_t)count;
    record->pieces = pieces;
    sys_base__region__zzprivate_list(record);
    *region = sys_base__region__zzprivate_make(pieces[0], charged, 0ull, 0ull,
                                               SYS__MEMORY__TRAITS_OF(SYS__MEMORY__CLASS_CARD, card, 0u)
                                                   | SYS__MEMORY__PLACED(family, shift), record);
    if (*region == 0ull) {
        sys_base__region__zzprivate_drop(record);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    return 0ull;
}

/* ⭐ A REGION OF THE REGISTERED CLASS RESERVED DIRECTLY (⚖ 2026-12-23 *"yes to all three"*): `bytes` of the host's RAM that
 * card `card` of `family` allocates mapped — page-locked, the card's kernels reading and writing it where it lies
 * (`sys__host_ram__allocate_mapped`: HIP's and CUDA's mapped host allocations, OpenCL 2's fine-grained SVM buffer, OpenCL
 * 1's mapped RAM: one buffer over the program's pages on a card whose memory is the host's, two copies kept in step on
 * another) — so a program has card-visible host memory on every card family, where `sys__memory__register` needs a family
 * that registers what it did not allocate. Its bytes are whole pages, charged to the host's RAM as an interleaved
 * reservation is — each node with a budget its share — since the family places the pages where it will; they are zeroed.
 * Its region is the card's view, as a registered region's is, and the host's pages are under it (a view's host field, an
 * element read). 0 and the region in `*region`, or the refusal: a family with no card (MECL: the processors'), a card it
 * has not (MECL), an option (OPCT), over the host's budget or refused by the family (MENR). */
static __device__ inline uint64_t sys_base__memory__zzprivate_reserve_mapped(unsigned card, uint64_t bytes, unsigned options,
                                                                            sys__silicon_family__id family, uint64_t* region) {
    if (family == SYS__SILICON_FAMILY__NONE || sys_base__memory__processors(family) || card >= sys__device__count(family))
        return SYS__MEMORY__FAULT_CLASS;
    if (options != 0u) return SYS__OPCODES__FAULT_TYPE;
    const uint64_t page = (uint64_t)sys_os__memory__page_bytes();
    if (bytes > UINT64_MAX - page) return SYS__MEMORY__FAULT_NOT_RESERVED;
    const uint64_t charged = (bytes + page - 1ull) / page * page;
    const uint64_t nodes = sys_base__memory__zzprivate_nodes();
    if (nodes == 0ull) return SYS__MEMORY__FAULT_NOT_RESERVED;           /* no host budget bound: nothing to charge */
    uint64_t shares[SYS__MEMORY__WORKERS_MAX];
    sys_base__memory__zzprivate_shares(charged, card, nodes, shares);
    if (!sys_base__memory__zzprivate_charge_late(SYS__MEMORY__CLASS_HOST_RAM, shares)) return SYS__MEMORY__FAULT_NOT_RESERVED;
    sys_base__region_record* record = sys_base__region__zzprivate_card_record(SYS__MEMORY__CLASS_REGISTERED, card, family);
    void* host = 0;
    void* card_first = 0;
    const uint32_t was = sys_base__memory__zzprivate_bind(family, card);
    const bool made = record != 0 && sys__host_ram__allocate_mapped(family, &host, &card_first, (size_t)charged) && host != 0;
    sys_base__memory__zzprivate_unbind(family, card, was);
    if (!made) {
        free(record);
        sys_base__memory__zzprivate_refund(SYS__MEMORY__CLASS_HOST_RAM, shares);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    memset(host, 0, (size_t)charged);
    record->charged = charged;
    record->nodes = nodes;
    record->registered_host = (char*)host;
    record->registered_card = (uint64_t)(uintptr_t)card_first;
    record->allocated = true;
    sys_base__region__zzprivate_list(record);
    *region = sys_base__region__zzprivate_make(record->registered_card, bytes, 0ull, 0ull,
                                               SYS__MEMORY__TRAITS_OF(SYS__MEMORY__CLASS_REGISTERED, card, 0u)
                                                   | SYS__MEMORY__PLACED(family, 0u), record);
    if (*region == 0ull) {
        sys_base__region__zzprivate_drop(record);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    return 0ull;
}

/* A reservation: `bytes` of `memory_class` on `worker`, charged to its budget, laid out as the options ask — a card's
 * memory by `family`, the worker's own (▶ `zzprivate_reserve_card`); the registered class the host's RAM `family`
 * allocates mapped for card `worker` (▶ `zzprivate_reserve_mapped`). 0 and the region in `*region` (its making's hold), or
 * the refusal: a class this build does not reserve (MECL), over the budget or refused by the system (MENR). */
static __device__ inline uint64_t sys_base__memory__reserve(unsigned memory_class, unsigned worker, uint64_t bytes,
                                                            unsigned options, sys__silicon_family__id family, uint64_t* region) {
    *region = 0ull;
    if (memory_class == SYS__MEMORY__CLASS_REGISTERED && worker < SYS__MEMORY__WORKERS_MAX)
        return sys_base__memory__zzprivate_reserve_mapped(worker, bytes, options, family, region);
    if (!sys_base__memory__budgeted(memory_class) || worker >= SYS__MEMORY__WORKERS_MAX) return SYS__MEMORY__FAULT_CLASS;
    if (memory_class == SYS__MEMORY__CLASS_CARD)
        return sys_base__memory__zzprivate_reserve_card(worker, bytes, options, family, region);
    const uint64_t page = (uint64_t)sys_os__memory__page_bytes();
    if (bytes > UINT64_MAX - 3u * page) return SYS__MEMORY__FAULT_NOT_RESERVED;
    const uint64_t charged = (bytes + page - 1ull) / page * page;     /* what the system maps is what the budget pays */
    /* an interleaved reservation spreads over the nodes with a budget, and is charged to each its share */
    const uint64_t budgeted = sys_base__memory__zzprivate_nodes();
    const uint64_t nodes = (options & SYS__MEMORY__OPTION_INTERLEAVE) != 0u ? budgeted : 0ull;
    if ((options & SYS__MEMORY__OPTION_INTERLEAVE) != 0u && nodes == 0ull) return SYS__MEMORY__FAULT_NOT_RESERVED;
    uint64_t shares[SYS__MEMORY__WORKERS_MAX];
    sys_base__memory__zzprivate_shares(charged, worker, nodes, shares);
    if (!sys_base__memory__zzprivate_charge_late(memory_class, shares)) return SYS__MEMORY__FAULT_NOT_RESERVED;
    sys_base__region_mapping mapping;
    if (!sys_base__region__reserve(bytes, worker, options, budgeted, true, &mapping)) {
        sys_base__memory__zzprivate_refund(memory_class, shares);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    sys_base__region_record* record = sys_base__region__zzprivate_record(&mapping, charged, nodes, memory_class, worker);
    if (record == 0) {
        sys_base__region__unmap(&mapping);
        sys_base__memory__zzprivate_refund(memory_class, shares);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    *region = sys_base__region__zzprivate_make((uint64_t)(uintptr_t)mapping.at, bytes, 0ull, 0ull,
                                               SYS__MEMORY__TRAITS_OF(memory_class, worker, options), record);
    if (*region == 0ull) {
        sys_base__region__zzprivate_drop(record);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    return 0ull;
}

/* ⭐ A CHILD: the next `bytes` of `parent` (▶ "A CARVE ASKS FOR A SIZE", `contracts/objects/memory.cuh`), holding the
 * parent — from the parent's cursor, on its carve alignment (256 bytes, a card's own where larger), its bytes rounded up
 * to it and no further than the parent's end, the cursor moved past them. A child of a card's region of several pieces
 * lies inside one piece: one that does not fit what is left of the cursor's piece starts at the next. 0 and the child in
 * `*child`, or the refusal: no region (MENO), a file's map (MECL: its spans are the file's, ▶ `sys__file__map`), no
 * bytes (OPCT), more than is left (MEFU). The child is its parent's class, worker and owner, its own cursor at 0. */
static __device__ inline uint64_t sys_base__memory__carve(uint64_t parent, uint64_t bytes, uint64_t* child) {
    *child = 0ull;
    if (!sys_base__region__is(parent)) return SYS__MEMORY__FAULT_NOT_REGION;
    sys__heap_node* body = sys__heap__object_full_address(parent);
    const uint64_t extent = body->args[SYS__MEMORY__EXTENT];
    const uint64_t traits = body->args[SYS__MEMORY__TRAITS] & ~SYS__MEMORY__LOCKED;
    if (SYS__MEMORY__CLASS_OF(traits) == SYS__MEMORY__CLASS_FILE) return SYS__MEMORY__FAULT_CLASS;
    if (bytes == 0ull) return SYS__OPCODES__FAULT_TYPE;
    const uint64_t shift = SYS__MEMORY__ALIGNMENT_SHIFT_OF(traits);
    const uint64_t alignment = (1ull << shift) > SYS__MEMORY__CARVE_ALIGNMENT ? 1ull << shift : SYS__MEMORY__CARVE_ALIGNMENT;
    if (bytes > extent) return SYS__MEMORY__FAULT_FULL;
    const uint64_t want = (bytes + alignment - 1ull) / alignment * alignment;
    const sys_base__region_record* record = body->args[SYS__MEMORY__RECORD] != 0ull
        ? sys_base__region__zzprivate_listed(body->args[SYS__MEMORY__RECORD]) : 0;
    if (body->args[SYS__MEMORY__RECORD] != 0ull && record == 0) return SYS__MEMORY__FAULT_NOT_REGION;   /* given back */
    const bool pieces = SYS__MEMORY__CLASS_OF(traits) == SYS__MEMORY__CLASS_CARD && record != 0 && record->piece_count > 1u;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);           /* two workers carving one region take turns */
    uint64_t* cursor = &body[1].args[SYS__MEMORY__CURSOR];
    uint64_t start = *cursor, base = 0ull, span = 0ull;
    bool fits = start <= extent;
    if (fits && pieces) {
        uint64_t index = start / record->piece_bytes;
        if (index < record->piece_count && want > record->piece_bytes - (start - index * record->piece_bytes)) {
            ++index;                                                     /* past what is left of this piece: the next */
            start = index * record->piece_bytes;
        }
        const uint64_t piece_end = index + 1u < record->piece_count ? (index + 1u) * record->piece_bytes : extent;
        fits = index < record->piece_count && start <= piece_end && want <= piece_end - start;
        if (fits) base = record->pieces[index] + (start - index * record->piece_bytes);
        span = want;
    } else if (fits) {
        span = want <= extent - start ? want : extent - start;          /* the last span ends at the region's end */
        fits = span >= bytes;
        base = body->args[SYS__MEMORY__BASE] + start;
    }
    if (fits) *cursor = start + want < extent ? start + want : extent;
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    if (!fits) return SYS__MEMORY__FAULT_FULL;
    (void)sys__heap_object__retain(parent);
    *child = sys_base__region__zzprivate_make(base, span, parent, body->args[SYS__MEMORY__OWNER], traits, 0);
    if (*child == 0ull) {
        (void)sys__heap_object__release(parent);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    return 0ull;
}

/* ⭐ WHAT A CARVE CAN STILL TAKE (⚖ 2026-12-24, the answers' 8a: *"(sys__memory__left region) — the bytes a carve can still
 * take"*): the most bytes one carve of `region` answers now, from its cursor — the rest of a region of one span; for a card's
 * region of several pieces the larger of the rest of the cursor's piece and a later piece whole, as a carve lies in one
 * piece. 0, or the refusal: no region (MENO), a file's map (MECL: it is not carved), a record given back (MENO). */
static __device__ inline uint64_t sys_base__memory__left(uint64_t region, uint64_t* bytes) {
    *bytes = 0ull;
    if (!sys_base__region__is(region)) return SYS__MEMORY__FAULT_NOT_REGION;
    sys__heap_node* body = sys__heap__object_full_address(region);
    const uint64_t extent = body->args[SYS__MEMORY__EXTENT];
    const uint64_t traits = body->args[SYS__MEMORY__TRAITS];
    if (SYS__MEMORY__CLASS_OF(traits) == SYS__MEMORY__CLASS_FILE) return SYS__MEMORY__FAULT_CLASS;
    const sys_base__region_record* record = body->args[SYS__MEMORY__RECORD] != 0ull
        ? sys_base__region__zzprivate_listed(body->args[SYS__MEMORY__RECORD]) : 0;
    if (body->args[SYS__MEMORY__RECORD] != 0ull && record == 0) return SYS__MEMORY__FAULT_NOT_REGION;   /* given back */
    const bool pieces = SYS__MEMORY__CLASS_OF(traits) == SYS__MEMORY__CLASS_CARD && record != 0 && record->piece_count > 1u;
    sys_os__lock__take(&sys_base__memory__zzprivate_lock);
    const uint64_t start = body[1].args[SYS__MEMORY__CURSOR];
    sys_os__lock__give(&sys_base__memory__zzprivate_lock);
    if (start >= extent) return 0ull;
    if (!pieces) { *bytes = extent - start; return 0ull; }
    const uint64_t index = start / record->piece_bytes;
    if (index >= record->piece_count) return 0ull;
    const uint64_t piece_end = index + 1u < record->piece_count ? (index + 1u) * record->piece_bytes : extent;
    uint64_t most = piece_end - start;
    for (uint64_t later = index + 1u; later < record->piece_count; ++later) {
        const uint64_t later_end = later + 1u < record->piece_count ? (later + 1u) * record->piece_bytes : extent;
        const uint64_t whole = later_end - later * record->piece_bytes;
        if (whole > most) most = whole;
    }
    *bytes = most;
    return 0ull;
}

/* ⭐ WHETHER A REGION'S CARD MARKS STEPS (⚖ 2026-12-24, the answers' 7: *"the region test asks the family"*): true where the
 * card the region lies on — a card's memory, or a host region registered with it — answers `sys__step__mark`, so the
 * region, let go, waits on the worklist for the card's step and its release waits for nothing; false where the family
 * marks none (OpenCL 1.2's, the processors'), whose release of a card's region waits for the whole card, and for the
 * host's memory and a file's map, whose release waits for nothing. Asking marks a step on that card. */
static __device__ inline bool sys_base__memory__steps(uint64_t region) {
    if (!sys_base__region__is(region)) return false;
    uint64_t root = region;
    while (sys__heap__object_full_address(root)->args[SYS__MEMORY__RECORD] == 0ull
           && sys__heap__object_full_address(root)->args[SYS__MEMORY__PARENT] != 0ull)
        root = sys__heap__object_full_address(root)->args[SYS__MEMORY__PARENT];
    const sys_base__region_record* record =
        sys_base__region__zzprivate_listed(sys__heap__object_full_address(root)->args[SYS__MEMORY__RECORD]);
    if (record == 0 || !sys_base__region__zzprivate_on_card(record)) return false;
    uint64_t step = 0ull;
    const uint32_t was = sys_base__memory__zzprivate_bind(record->family, record->worker);
    const bool marked = sys__step__mark(record->family, &step);
    sys_base__memory__zzprivate_unbind(record->family, record->worker, was);
    return marked;
}

/* The region's pages held in RAM. 0, or the refusal: no region (MENO), the system's limit (MENL). A lock lasts as long as
 * the memory: the mapping's end lets it go, and a child's release does not — a sibling may have locked the same pages. */
static __device__ inline uint64_t sys_base__memory__lock(uint64_t region) {
    if (!sys_base__region__is(region)) return SYS__MEMORY__FAULT_NOT_REGION;
    sys__heap_node* body = sys__heap__object_full_address(region);
    const unsigned memory_class = (unsigned)SYS__MEMORY__CLASS_OF(body->args[SYS__MEMORY__TRAITS]);
    if (memory_class != SYS__MEMORY__CLASS_HOST_RAM && memory_class != SYS__MEMORY__CLASS_FILE) return SYS__MEMORY__FAULT_CLASS;
    char* pages = sys_base__region__pages(region);
    if (pages == 0) return SYS__MEMORY__FAULT_NOT_REGION;
    if (!sys_os__memory__lock(pages, (size_t)body->args[SYS__MEMORY__EXTENT])) return SYS__MEMORY__FAULT_NOT_LOCKED;
    body->args[SYS__MEMORY__TRAITS] |= SYS__MEMORY__LOCKED;
    return 0ull;
}

/* A file's span as a region: `bytes` of the file `handle` names from `offset`, copy-on-write. 0 and the region in
 * `*region`, or the refusal: a handle that names no open file (OPCT), a span past the file's end (MOOB), the system's
 * refusal (MENR). Its worker is 0: the mapping is placed where it is first read. */
static __device__ inline uint64_t sys_base__file__map(uint64_t handle, uint64_t offset, uint64_t bytes, uint64_t* region) {
    *region = 0ull;
    if (!sys_base__file__issued(handle) || bytes == 0ull) return SYS__OPCODES__FAULT_TYPE;
    const sys_os__file file = (sys_os__file)sys_base__file__descriptor(handle);
    const int64_t size = sys_os__file__size(file);
    if (size < 0) return SYS__OPCODES__FAULT_TYPE;
    if (offset > (uint64_t)size || bytes > (uint64_t)size - offset) return SYS__MEMORY_BOUNDS__FAULT_OUT_OF_BOUNDS;
    sys_base__region_mapping mapping;
    char* first = 0;
    if (!sys_base__region__map_file(file, offset, bytes, true, &mapping, &first))
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    sys_base__region_record* record = sys_base__region__zzprivate_record(&mapping, 0ull, 0ull, SYS__MEMORY__CLASS_FILE, 0u);
    if (record == 0) {
        sys_base__region__unmap(&mapping);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    *region = sys_base__region__zzprivate_make((uint64_t)(uintptr_t)first, bytes, 0ull, 0ull,
                                               SYS__MEMORY__TRAITS_OF(SYS__MEMORY__CLASS_FILE, 0u, 0u), record);
    if (*region == 0ull) {
        sys_base__region__zzprivate_drop(record);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    return 0ull;
}

/* ── A FILE READ INTO A REGION (the loader's words, M1) ───────────────────────────────────────────────────────────── */

/* `rows` rows of `row_bytes`, the first at `offset` of the file and each `stride` past the one before, into `region` one
 * after another from its first byte — one row of `row_bytes` at `offset` when `rows` is 1. 0, or the refusal: no region
 * (MENO), more bytes than the region spans (MOOB), a handle that names no open file (OPCT), a span the file has not or a
 * read the system refused (SFRD). */
static __device__ inline uint64_t sys_base__file__read_rows(uint64_t handle, uint64_t offset, uint64_t row_bytes,
                                                            uint64_t rows, uint64_t stride, uint64_t region) {
    if (!sys_base__region__is(region)) return SYS__MEMORY__FAULT_NOT_REGION;
    uint64_t at = 0ull, extent = 0ull;
    sys_base__region__span(region, &at, &extent);
    if (row_bytes != 0ull && rows > extent / row_bytes) return SYS__MEMORY_BOUNDS__FAULT_OUT_OF_BOUNDS;
    if (!sys_base__file__issued(handle)) return SYS__OPCODES__FAULT_TYPE;
    const int64_t size = sys_os__file__size((sys_os__file)sys_base__file__descriptor(handle));
    if (size < 0) return SYS__OPCODES__FAULT_TYPE;
    if (rows == 0ull || row_bytes == 0ull) return 0ull;
    /* the last row's end, compared as lengths: offset + (rows - 1) * stride + row_bytes <= size */
    if (stride != 0ull && rows - 1ull > (UINT64_MAX - row_bytes) / stride) return SYS__FILE__FAULT_READ;
    const uint64_t last = (rows - 1ull) * stride;
    if (offset > (uint64_t)size || last > (uint64_t)size - offset || row_bytes > (uint64_t)size - offset - last)
        return SYS__FILE__FAULT_READ;
    const uint64_t traits = sys__heap__object_full_address(region)->args[SYS__MEMORY__TRAITS];
    if (SYS__MEMORY__CLASS_OF(traits) == SYS__MEMORY__CLASS_CARD) {
        /* ⭐ A CARD'S MEMORY STRAIGHT FROM THE FILE, by its family's read (through a bounce buffer and its copy) on its card */
        const sys__silicon_family__id family = (sys__silicon_family__id)SYS__MEMORY__FAMILY_OF(traits);
        const uint32_t card = (uint32_t)SYS__MEMORY__WORKER_OF(traits);
        const uint32_t was = sys_base__memory__zzprivate_bind(family, card);
        bool read = true;
        for (uint64_t r = 0ull; read && r < rows; ++r)
            read = sys__file__read(family, handle, offset + r * stride, row_bytes, (void*)(uintptr_t)(at + r * row_bytes));
        sys_base__memory__zzprivate_unbind(family, card, was);
        return read ? 0ull : SYS__FILE__FAULT_READ;
    }
    char* to = sys_base__region__pages(region);
    if (to == 0) return SYS__MEMORY__FAULT_NOT_REGION;
    for (uint64_t r = 0ull; r < rows; ++r)
        if (!sys_base__file__read(handle, offset + r * stride, row_bytes, to + r * row_bytes)) return SYS__FILE__FAULT_READ;
    return 0ull;
}

/* ── A HOST REGION REGISTERED WITH A CARD (▶ the starting sheet §3) ─────────────────────────────────────────────────── */

/* ⭐ `host` — a region of the host's RAM — registered with card `card` of `family`: its pages page-locked and mapped for the
 * card, once (it costs time a GB, so a load does it, not a token), and a new region of class registered whose span is
 * the card's view of them (`hipHostGetDevicePointer`'s, resolved by the family; never answered to a program), holding
 * `host`. Its last hold going waits for the card, then gives the registration up. 0 and the region in `*region`, or the
 * refusal: no region (MENO), a region that is not the host's RAM, a card the family has not, or a family that registers
 * nothing it did not allocate — the processors', OpenCL's — or a registration the system refused (MECL). */
static __device__ inline uint64_t sys_base__memory__register(uint64_t host, unsigned card, sys__silicon_family__id family,
                                                             uint64_t* region) {
    (void)sys_base__memory__zzprivate_drain(false, false);
    *region = 0ull;
    if (!sys_base__region__is(host)) return SYS__MEMORY__FAULT_NOT_REGION;
    const sys__heap_node* body = sys__heap__object_full_address(host);
    if (SYS__MEMORY__CLASS_OF(body->args[SYS__MEMORY__TRAITS]) != SYS__MEMORY__CLASS_HOST_RAM
        || card >= SYS__MEMORY__WORKERS_MAX || family == SYS__SILICON_FAMILY__NONE || sys_base__memory__processors(family)
        || card >= sys__device__count(family))
        return SYS__MEMORY__FAULT_CLASS;
    char* pages = sys_base__region__pages(host);
    if (pages == 0) return SYS__MEMORY__FAULT_NOT_REGION;
    const uint64_t extent = body->args[SYS__MEMORY__EXTENT];
    /* the whole pages the span lies in: a reservation commits whole pages, so they are all its own */
    const uint64_t page = (uint64_t)sys_os__memory__page_bytes();
    char* first = pages - (uintptr_t)pages % page;
    const uint64_t span = ((uint64_t)(uintptr_t)(pages - first) + extent + page - 1ull) / page * page;
    sys_base__region_record* record = sys_base__region__zzprivate_card_record(SYS__MEMORY__CLASS_REGISTERED, card, family);
    if (record == 0) return SYS__MEMORY__FAULT_NOT_RESERVED;
    void* card_first = 0;
    const uint32_t was = sys_base__memory__zzprivate_bind(family, card);
    const bool registered = sys__host_ram__register(family, first, (size_t)span, &card_first);
    sys_base__memory__zzprivate_unbind(family, card, was);
    if (!registered) { free(record); return SYS__MEMORY__FAULT_CLASS; }
    record->registered_host = first;
    record->registered_card = (uint64_t)(uintptr_t)card_first;
    sys_base__region__zzprivate_list(record);
    (void)sys__heap_object__retain(host);
    *region = sys_base__region__zzprivate_make(record->registered_card + (uint64_t)(uintptr_t)(pages - first), extent, host,
                                               body->args[SYS__MEMORY__OWNER],
                                               SYS__MEMORY__TRAITS_OF(SYS__MEMORY__CLASS_REGISTERED, card, 0u)
                                                   | SYS__MEMORY__PLACED(family, 0u), record);
    if (*region == 0ull) {
        (void)sys__heap_object__release(host);
        sys_base__region__zzprivate_drop(record);
        return SYS__MEMORY__FAULT_NOT_RESERVED;
    }
    return 0ull;
}

#endif /* SILVANN__PACKAGES_SYS_CPU_REGION_CUH */

