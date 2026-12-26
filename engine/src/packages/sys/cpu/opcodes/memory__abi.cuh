#ifndef SILVANN__PACKAGES_SYS_CPU_OPCODES_MEMORY__ABI_CUH
#define SILVANN__PACKAGES_SYS_CPU_OPCODES_MEMORY__ABI_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../region.cuh"         /* the regions' C: the budget, the reservations, the carves, the maps */
#include "../silicon/pad.cuh"    /* a card's landing pad, over a region of the registered class */
#include "opcodes.cuh"           /* how a verb answers, and how it refuses */
#include "verb_abi.cuh"          /* the verb boundary, and the adapter it makes */

/* ══ THE MEMORY WORDS — A REGION REACHED FROM A PROGRAM (▶ `contracts/objects/memory.cuh`) ═══════════════════════════════
 * ⚖ 2026-12-22 *"i think sys__memory is the right word tho"* · *"i'd have a method that tells me the available memory and
 * when you try to reserve if it fails it should have a MENR memory not reserved as an error code"*. A region answers as a
 * reference; its address never does — a program reads a region's bytes through a verb handed the region, or a view of it
 * (`nn__vector__view`), and a span that leaves it is refused with MOOB. */

/* An int operand: its value in `*value`, or false. */
static __device__ inline bool sys_abi__memory__zzprivate_int(const sys__heap_node* cell, uint64_t* value) {
    if (cell->dtype != SYS__KIND__VALUE_INT) return false;
    *value = cell->args[0];
    return true;
}

/* A region operand: its offset, or 0 for a cell that names none. */
static __device__ inline uint64_t sys_abi__memory__zzprivate_region(const sys__heap_node* cell) {
    if (!sys__heap_node__carries_reference(cell->dtype) || !sys_base__region__is(cell->args[0])) return 0ull;
    return cell->args[0];
}

/* A region made by a word, answered with the making's hold — or the refusal. */
static __device__ inline sys__heap_node sys_abi__memory__zzprivate_answer(uint64_t fault_reason, uint64_t region) {
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return sys__heap_object__reference_to(region);
}

static __device__ inline sys__heap_node sys_abi__memory__zzprivate_number(uint64_t value) {
    sys__heap_node n = sys__heap_node__nothing();
    n.dtype = SYS__KIND__VALUE_INT; n.args[0] = value;
    return n;
}

/* A class and a worker operand, each an int below its bound: false where either is not. */
static __device__ inline bool sys_abi__memory__zzprivate_class_worker(const sys__heap_node* argv, uint64_t* memory_class,
                                                                      uint64_t* worker) {
    return sys_abi__memory__zzprivate_int(&argv[0], memory_class) && sys_abi__memory__zzprivate_int(&argv[1], worker)
        && *memory_class != 0ull && *memory_class < SYS__MEMORY__CLASSES && *worker < SYS__MEMORY__WORKERS_MAX;
}

/* `(sys__memory__available class:int worker:int) -> int` — the bytes a reservation of the class on the worker can still take:
 * the budget the start bound, less what is reserved: the host's RAM on a NUMA node, a card's memory on a card. A class with
 * no budget — a file's map, a registered region — is refused (MECL); a class or worker that is no number below its bound
 * (OPCT). */
static __device__ sys__heap_node sys_abi__memory__available(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t memory_class = 0ull, worker = 0ull, bytes = 0ull;
    if (!sys_abi__memory__zzprivate_class_worker(argv, &memory_class, &worker))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t fault_reason = sys_base__memory__available((unsigned)memory_class, (unsigned)worker, &bytes);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return sys_abi__memory__zzprivate_number(bytes);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__memory__available)

/* `(sys__memory__reserve class:int worker:int bytes:int options:int) -> region` — `bytes` of the class on the worker,
 * committed now and charged to the budget. The host's RAM on a NUMA node: its pages bound to the worker's node and
 * charged there, or spread over every node with a budget with `sys__memory__option__interleave` and charged to each its
 * share, huge pages asked with `sys__memory__option__huge_pages` (0 for neither), and an untouchable page each side. A
 * card's memory on a card of the family this computation runs on, zeroed, its bytes rounded up to its alignment (256
 * at least), options 0. The registered class on a card: host RAM that card's family allocates mapped — its kernels read
 * and write it where it lies, the host reads it through a view — zeroed, whole pages charged to the host's RAM as an
 * interleaved reservation is (each node its share), options 0. Refused over the budget — a node's share over its own, interleaved — or where the system or the
 * card would not give the memory (MENR), for a class this build or this family does not reserve (MECL: a card's memory
 * on the processors'), for no bytes or an option it does not know (OPCT). */
static __device__ sys__heap_node sys_abi__memory__reserve(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t memory_class = 0ull, worker = 0ull, bytes = 0ull, options = 0ull;
    if (!sys_abi__memory__zzprivate_class_worker(argv, &memory_class, &worker)
        || !sys_abi__memory__zzprivate_int(&argv[2], &bytes) || !sys_abi__memory__zzprivate_int(&argv[3], &options)
        || bytes == 0ull || (options & ~(uint64_t)SYS__MEMORY__OPTIONS_KNOWN) != 0ull)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t region = 0ull;
    const uint64_t fault_reason = sys_base__memory__reserve((unsigned)memory_class, (unsigned)worker, bytes, (unsigned)options,
                                                            ctx == 0 ? SYS__SILICON_FAMILY__NONE : ctx->family, &region);
    return sys_abi__memory__zzprivate_answer(fault_reason, region);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__memory__reserve)

/* `(sys__memory__carve region:region bytes:int) -> region` — the region's next `bytes`, a child holding its parent, so the
 * parent's memory lasts as long as any child: a buffer's span, a vector's storage, a slot's. A program asks for a size,
 * never a place: each child starts where the last one ended, on the region's alignment (256 bytes, a card's own where
 * larger), its bytes rounded up to it, and a child of a card's region of several pieces lies in one of them. More than is
 * left is refused (MEFU), a file's map (MECL: a file's span is named by its offset — `sys__file__map`), no bytes (OPCT),
 * and no region (MENO). */
static __device__ sys__heap_node sys_abi__memory__carve(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t bytes = 0ull;
    if (!sys_abi__memory__zzprivate_int(&argv[1], &bytes)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t parent = sys_abi__memory__zzprivate_region(&argv[0]);
    if (parent == 0ull) return sys__engine__abi__error(SYS__MEMORY__FAULT_NOT_REGION);
    uint64_t child = 0ull;
    const uint64_t fault_reason = sys_base__memory__carve(parent, bytes, &child);
    return sys_abi__memory__zzprivate_answer(fault_reason, child);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__memory__carve)

/* `(sys__memory__lock region:region) -> region` — the region's pages held in RAM, never paged out, for as long as its memory
 * lasts; answers the region. Refused where the system's limit says no (MENL: RLIMIT_MEMLOCK, small in containers), for a
 * card's memory or a registered region (MECL), and no region (MENO). */
static __device__ sys__heap_node sys_abi__memory__lock(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t region = sys_abi__memory__zzprivate_region(&argv[0]);
    if (region == 0ull) return sys__engine__abi__error(SYS__MEMORY__FAULT_NOT_REGION);
    const uint64_t fault_reason = sys_base__memory__lock(region);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    (void)sys__heap_object__retain(region);
    return sys__heap_object__reference_to(region);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__memory__lock)

/* `(sys__file__map handle:int offset:int bytes:int) -> region` — `bytes` of the file `sys__file__open` answered `handle` for, from
 * `offset`, as a region of class file: copy-on-write, so a write lands in this process's copy of the page and never in
 * the file. A span past the file's end is refused (MOOB) — its pages would fault where they are read — a handle that
 * names no open file (OPCT), and the system's refusal (MENR). It takes no budget. */
static __device__ sys__heap_node sys_abi__file__map(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t handle = 0ull, offset = 0ull, bytes = 0ull;
    if (!sys_abi__memory__zzprivate_int(&argv[0], &handle) || !sys_abi__memory__zzprivate_int(&argv[1], &offset)
        || !sys_abi__memory__zzprivate_int(&argv[2], &bytes))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t region = 0ull;
    const uint64_t fault_reason = sys_base__file__map(handle, offset, bytes, &region);
    return sys_abi__memory__zzprivate_answer(fault_reason, region);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__file__map)

/* `(sys__memory__bytes region:region) -> int` — how many bytes the region spans. No region (MENO). */
static __device__ sys__heap_node sys_abi__memory__bytes(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t region = sys_abi__memory__zzprivate_region(&argv[0]);
    if (region == 0ull) return sys__engine__abi__error(SYS__MEMORY__FAULT_NOT_REGION);
    uint64_t at = 0ull, bytes = 0ull;
    sys_base__region__span(region, &at, &bytes);
    return sys_abi__memory__zzprivate_number(bytes);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__memory__bytes)

/* `(sys__memory__worker region:region) -> int` — the worker the region belongs to: a NUMA node for the host's RAM, the card for
 * a card's memory and a registered region. No region (MENO). */
static __device__ sys__heap_node sys_abi__memory__worker(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t region = sys_abi__memory__zzprivate_region(&argv[0]);
    if (region == 0ull) return sys__engine__abi__error(SYS__MEMORY__FAULT_NOT_REGION);
    return sys_abi__memory__zzprivate_number(
        SYS__MEMORY__WORKER_OF(sys__heap__object_full_address(region)->args[SYS__MEMORY__TRAITS]));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__memory__worker)

/* `(sys__memory__register region:region card:int) -> region` — a region of the host's RAM registered with a card of the family
 * this computation runs on: a new region of class registered, the card's view of the same bytes, holding the host
 * region; a card's verb reads and writes it where the host region is refused it (NBOW). Its pages are page-locked and
 * mapped once, at load — it costs time a GB — and given up when its last hold goes, after the card's queued work. Refused
 * for a region that is not the host's RAM, on a family that registers nothing it did not allocate (the processors',
 * OpenCL's), or where the system would not (MECL), and no region (MENO). */
static __device__ sys__heap_node sys_abi__memory__register(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t card = 0ull;
    if (!sys_abi__memory__zzprivate_int(&argv[1], &card) || card >= SYS__MEMORY__WORKERS_MAX)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t host = sys_abi__memory__zzprivate_region(&argv[0]);
    if (host == 0ull) return sys__engine__abi__error(SYS__MEMORY__FAULT_NOT_REGION);
    uint64_t region = 0ull;
    const uint64_t fault_reason = sys_base__memory__register(host, (unsigned)card, ctx == 0 ? SYS__SILICON_FAMILY__NONE : ctx->family,
                                                             &region);
    return sys_abi__memory__zzprivate_answer(fault_reason, region);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__memory__register)

/* `(sys__memory__left region:region) -> int` — the bytes a carve of the region can still take: the most one carve answers
 * now (▶ `sys_base__memory__left`), so a program asks before it carves rather than meeting MEFU. No region (MENO), a
 * file's map (MECL). */
static __device__ sys__heap_node sys_abi__memory__left(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t region = sys_abi__memory__zzprivate_region(&argv[0]);
    if (region == 0ull) return sys__engine__abi__error(SYS__MEMORY__FAULT_NOT_REGION);
    uint64_t bytes = 0ull;
    const uint64_t fault_reason = sys_base__memory__left(region, &bytes);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return sys_abi__memory__zzprivate_number(bytes);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__memory__left)

/* `(sys__memory__steps region:region) -> truth` — whether the region's card marks steps: #t where a region of it, let go,
 * waits for the card's step and its release waits for nothing; #f where the family marks none (its release of a card's
 * region waits for the whole card) and for the host's memory (its release waits for nothing). No region (MENO). */
static __device__ sys__heap_node sys_abi__memory__steps(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t region = sys_abi__memory__zzprivate_region(&argv[0]);
    if (region == 0ull) return sys__engine__abi__error(SYS__MEMORY__FAULT_NOT_REGION);
    return sys__opcodes__truth(sys_base__memory__steps(region));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__memory__steps)

/* ── ⭐ A CARD'S LANDING PAD, OVER A REGION (NN-115, ▶ `silicon/pad.cuh`; v4 part 3 M4, the starting sheet §9) ─────────────
 * ⚖ 2026-12-23 *"the staging pads become a mapped region and their move a region-to-region copy word"*: the pad's chunks are
 * a region of the registered class the program reserved on its card — host RAM the card's family allocated mapped,
 * charged to the host's budget — and the pad holds it while it is open; a move names regions, never an address. */

/* `(sys__pinned_ram_pad__open region:region up:int down:int) -> int` — the calling worker's card's landing pad over
 * `region`, a region of the registered class on that card (`(sys__memory__reserve sys__memory__class__registered card bytes
 * 0)`): `up` chunks for what goes to the card and `down` for what comes back, the region's bytes shared among them in
 * whole pages; the pad holds the region until it is closed or opened over another. Answers `up + down`; the same shape
 * again is the pad already there, over the region it holds (the one asked goes unused), and the card's tier of experts
 * streams through it. Refused: no region (MENO),
 * one of another class or card (MECL), counts that are no numbers above 0 or more chunks than a pad has (OPCT), chunks
 * of less than a page or a pad that would not open (SPAO). */
static __device__ sys__heap_node sys_abi__pinned_ram_pad__open(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t up = 0ull, down = 0ull;
    if (!sys_abi__memory__zzprivate_int(&argv[1], &up) || !sys_abi__memory__zzprivate_int(&argv[2], &down) || up == 0ull
        || down == 0ull || up + down > SYS__PAD__CHUNKS_MAX)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t region = sys_abi__memory__zzprivate_region(&argv[0]);
    if (region == 0ull) return sys__engine__abi__error(SYS__MEMORY__FAULT_NOT_REGION);
    const uint64_t traits = sys__heap__object_full_address(region)->args[SYS__MEMORY__TRAITS];
    if (ctx == 0 || SYS__MEMORY__CLASS_OF(traits) != SYS__MEMORY__CLASS_REGISTERED
        || !sys_base__region__reachable(region, ctx->family, ctx->device))
        return sys__engine__abi__error(SYS__MEMORY__FAULT_CLASS);
    uint64_t card = 0ull, bytes = 0ull;
    sys_base__region__span(region, &card, &bytes);
    char* host = sys_base__region__pages(region);
    const uint64_t chunk_bytes = (bytes / (up + down)) & ~4095ull;
    if (host == 0 || chunk_bytes == 0ull) return sys__engine__abi__error(SYS__PAD__FAULT_OPEN);
    const sys__pad* before = sys__pinned_ram_pad__of(ctx->family, ctx->device);
    const uint64_t held = before != 0 ? before->region : 0ull;
    if (!sys__pinned_ram_pad__open(ctx->family, ctx->device, (unsigned)up, (unsigned)down, chunk_bytes, host, (void*)(uintptr_t)card))
        return sys__engine__abi__error(SYS__PAD__FAULT_OPEN);
    sys__pad* p = sys__pinned_ram_pad__of(ctx->family, ctx->device);
    if (p != 0 && p->base == host && p->region != region) {   /* a new pad over the region: it holds it, the last let go */
        (void)sys__heap_object__retain(region);
        p->region = region;
        if (held != 0ull) (void)sys__heap_object__release(held);
    }
    return sys_abi__memory__zzprivate_number(up + down);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__pinned_ram_pad__open)

/* One side of a move: a region of `memory_class` (a host side: the host's RAM, or a file's map where it is read) reached
 * there — the card's on the calling worker's card — its address and bytes; an int 0 for none, which answers 0 bytes. 0, or
 * the refusal. */
static __device__ inline uint64_t sys_abi__pinned_ram_pad__zzprivate_side(const sys__heap_node* cell, bool card_side, bool read,
                                                                         const sys__engine__ctx* ctx, uint64_t* at,
                                                                         uint64_t* bytes) {
    *at = 0ull; *bytes = 0ull;
    if (cell->dtype == SYS__KIND__VALUE_INT && cell->args[0] == 0ull) return 0ull;
    const uint64_t region = sys_abi__memory__zzprivate_region(cell);
    if (region == 0ull) return SYS__MEMORY__FAULT_NOT_REGION;
    const unsigned memory_class = (unsigned)SYS__MEMORY__CLASS_OF(sys__heap__object_full_address(region)->args[SYS__MEMORY__TRAITS]);
    uint64_t base = 0ull;
    sys_base__region__span(region, &base, bytes);
    if (card_side) {
        if (memory_class != SYS__MEMORY__CLASS_CARD || !sys_base__region__reachable(region, ctx->family, ctx->device))
            return SYS__MEMORY__FAULT_CLASS;
        if (!sys_base__region__holds(region, base, *bytes)) return SYS__MEMORY_BOUNDS__FAULT_OUT_OF_BOUNDS;   /* past its first piece */
        *at = base;
        return 0ull;
    }
    if (memory_class != SYS__MEMORY__CLASS_HOST_RAM && !(read && memory_class == SYS__MEMORY__CLASS_FILE))
        return SYS__MEMORY__FAULT_CLASS;
    *at = (uint64_t)(uintptr_t)sys_base__region__pages(region);
    return *at == 0ull ? SYS__MEMORY__FAULT_NOT_REGION : 0ull;
}

/* `(sys__pinned_ram_pad__move card_to:region host_from:region host_to:region card_from:region [threads:int]) -> int` — a
 * region-to-region copy through the calling worker's card's pad, both ways at once: `host_from`'s bytes (the host's RAM,
 * or a file's map) to the card's region `card_to` from its first byte, and the card's region `card_from`'s bytes into the
 * host's RAM `host_to` — each way 0 for none — by `threads` threads (1 when left out); the bytes moved. A side's bytes past
 * the region it goes into (MOOB), a region of another class or card (MECL), no region (MENO), no pad or a copy that
 * failed (SPAM) refused. */
static __device__ sys__heap_node sys_abi__pinned_ram_pad__move(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t threads = 1ull;
    if (argc == 5u && (!sys_abi__memory__zzprivate_int(&argv[4], &threads) || threads == 0ull || threads > SYS__PAD__THREADS_MAX))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (ctx == 0) return sys__engine__abi__error(SYS__MEMORY__FAULT_CLASS);
    uint64_t card_to = 0ull, card_to_bytes = 0ull, host_from = 0ull, up = 0ull;
    uint64_t host_to = 0ull, host_to_bytes = 0ull, card_from = 0ull, down = 0ull;
    uint64_t fault_reason = sys_abi__pinned_ram_pad__zzprivate_side(&argv[0], true, false, ctx, &card_to, &card_to_bytes);
    if (fault_reason == 0ull) fault_reason = sys_abi__pinned_ram_pad__zzprivate_side(&argv[1], false, true, ctx, &host_from, &up);
    if (fault_reason == 0ull) fault_reason = sys_abi__pinned_ram_pad__zzprivate_side(&argv[2], false, false, ctx, &host_to, &host_to_bytes);
    if (fault_reason == 0ull) fault_reason = sys_abi__pinned_ram_pad__zzprivate_side(&argv[3], true, false, ctx, &card_from, &down);
    if (fault_reason == 0ull && ((card_to == 0ull) != (host_from == 0ull) || (host_to == 0ull) != (card_from == 0ull)))
        fault_reason = SYS__OPCODES__FAULT_TYPE;                                  /* a way is both its regions or neither */
    if (fault_reason == 0ull && (up > card_to_bytes || down > host_to_bytes)) fault_reason = SYS__MEMORY_BOUNDS__FAULT_OUT_OF_BOUNDS;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!sys__pinned_ram_pad__move(sys__pinned_ram_pad__of(ctx->family, ctx->device), (void*)(uintptr_t)card_to,
                                   (const void*)(uintptr_t)host_from, up, (void*)(uintptr_t)host_to,
                                   (const void*)(uintptr_t)card_from, down, (unsigned)threads))
        return sys__engine__abi__error(SYS__PAD__FAULT_MOVE);
    return sys_abi__memory__zzprivate_number(up + down);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__pinned_ram_pad__move)

/* `(sys__pinned_ram_pad__close) -> nothing` — the calling worker's card's pad given back, its copies reached, and the region
 * it was over let go. */
static __device__ sys__heap_node sys_abi__pinned_ram_pad__close(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)argv;
    if (argc != 0u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const sys__pad* p = sys__pinned_ram_pad__of(ctx->family, ctx->device);
    const uint64_t held = p != 0 ? p->region : 0ull;
    sys__pinned_ram_pad__close(ctx->family, ctx->device);
    if (held != 0ull) (void)sys__heap_object__release(held);
    return sys__heap_node__nothing();
}
SYS__ENGINE__ABI__ENTRY(sys_abi__pinned_ram_pad__close)

#endif /* SILVANN__PACKAGES_SYS_CPU_OPCODES_MEMORY__ABI_CUH */
