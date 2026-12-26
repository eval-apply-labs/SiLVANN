#ifndef SILVANN__PACKAGES_SYS_CPU_SILICON_SILICON_FAMILY_CUH
#define SILVANN__PACKAGES_SYS_CPU_SILICON_SILICON_FAMILY_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../../contracts/abi/silicon_family.cuh"   /* what a family is */
#include "../../contracts/abi/gpu.cuh"       /* sys's doors, which every family carries first */
#include "../../../manifest__header.cuh"     /* sys's package id, where its doors sit in a family */


/* ══ ⭐⭐⭐ WHICH SILICON, NAMED BY THE CALLER ═══════════════════════════════════════════════════════════
 *
 * ⚖ *"we build for all architectures and depending on which one it is we choose the correct fill
 * method."* The program keeps one family per id it was given, and every operation names the family it is
 * for. So two machines on two different cards can live in one process — which is what one worker per GPU
 * needs — and nothing decides for a caller which silicon it meant.
 * ⛳ ONE PER FAMILY, NOT ONE PER DEVICE. Which device of a family an operation reaches is the calling
 * thread's bound one: `sys__device__bind`, below.
 * ⛳ `sys` ASKS A FAMILY THROUGH ITS OWN DOOR TABLE, as every package does — ⚖ *"card is actually more
 * correctly described as the sys doors"*. A family nobody offered has an empty slot, and every door
 * refuses on it rather than reaching another family's.
 * ⛔ THE COST IS ONE INDIRECT CALL PER `hipMalloc`-SCALE OPERATION, which is not a cost.
 */

/* ══ A FAMILY, LOADED OR COMPILED IN ═══════════════════════════════════════════════════════════════════
 * ⚖ *"the gpu side becomes a separate binary that is loaded at the start of the cpu session."* Whoever
 * loads the binary — the wheel, from Python, which is what keeps the environment out of the program —
 * hands its table here. The host's is offered the same way, compiled in (`silicon_families/host/`).
 * ▶ `contracts/abi/silicon_family.cuh` for what a family is. */
static const sys__silicon_family* sys__silicon_family__zzprivate_table[SYS__SILICON_FAMILY__SLOTS];
static sys__silicon_family__id     sys__silicon_family__zzprivate_first_offered = SYS__SILICON_FAMILY__NONE;

/* A package's door table in a family, untyped, or nothing when the family carries none for it. */
static inline const void* sys__silicon__zzprivate_dispatcher_in(const sys__silicon_family* family, uint64_t package_id) {
    if (family == 0 || family->package_dispatchers == 0 || package_id >= (uint64_t)family->package_count) return 0;
    return family->package_dispatchers[package_id];
}

/* `sys`'s door table on a family, or nothing when the family has none this program can read. */
static inline const sys__dispatcher* sys__silicon__zzprivate_sys_dispatcher(const sys__silicon_family* family) {
    const sys__dispatcher* dispatcher = (const sys__dispatcher*)sys__silicon__zzprivate_dispatcher_in(family, sys_pkg_id);
    return (dispatcher != 0 && dispatcher->size >= (uint32_t)sizeof(sys__dispatcher)) ? dispatcher : 0;
}

/* ⛔ A TABLE OF ANOTHER VERSION, OR SMALLER THAN THIS PROGRAM READS, IS REFUSED — its pointers would not be
 * where this code looks for them. So is one without `sys`'s doors, or without the three that say which
 * device a worker is on. A second family for the same id is refused rather than replacing the first: two
 * claiming one id is a build that loaded something twice, and quietly keeping either would hide it. */
static inline bool sys__silicon_family__offer(const sys__silicon_family* family) {
    if (family == 0 || family->abi_version != SYS__SILICON_FAMILY__ABI_VERSION) return false;
    if (family->size < (uint32_t)sizeof(sys__silicon_family)) return false;
    if (family->id >= (sys__silicon_family__id)SYS__SILICON_FAMILY__SLOTS || family->name == 0) return false;
    const sys__dispatcher* dispatcher = sys__silicon__zzprivate_sys_dispatcher(family);
    if (dispatcher == 0 || dispatcher->sys__device__count == 0 || dispatcher->sys__device__bind == 0 || dispatcher->sys__device__bound == 0) return false;
    if (sys__silicon_family__zzprivate_table[family->id] != 0) return false;
    sys__silicon_family__zzprivate_table[family->id] = family;
    if (sys__silicon_family__zzprivate_first_offered == SYS__SILICON_FAMILY__NONE)
        sys__silicon_family__zzprivate_first_offered = family->id;
    return true;
}

/* The family offered for this id, or nothing. */
static inline const sys__silicon_family* sys__silicon_family__of(sys__silicon_family__id family) {
    return (family < (sys__silicon_family__id)SYS__SILICON_FAMILY__SLOTS) ? sys__silicon_family__zzprivate_table[family] : 0;
}

/* Whether a family was offered for this id. */
static inline bool sys__silicon_family__has(sys__silicon_family__id family) {
    return sys__silicon_family__of(family) != 0;
}

/* The family offered under this name, or `SYS__SILICON_FAMILY__NONE`.
 * ⛳ BY NAME, because what asks is a boot, and a name is what a boot is told — and the name is the one the
 * family's own table gives, so sys keeps no list of them. It refuses a family nobody offered rather than
 * falling back: a caller that asked for one family and silently got another would be told it had what it
 * asked for. */
static inline sys__silicon_family__id sys__silicon_family__named(const char* name) {
    sys__silicon_family__id i;
    if (name == 0) return SYS__SILICON_FAMILY__NONE;
    for (i = 0u; i < (sys__silicon_family__id)SYS__SILICON_FAMILY__SLOTS; ++i) {
        if (sys__silicon_family__zzprivate_table[i] == 0) continue;
        const char *a = sys__silicon_family__zzprivate_table[i]->name, *b = name;
        while (*a && *a == *b) { ++a; ++b; }
        if (*a == 0 && *b == 0) return i;
    }
    return SYS__SILICON_FAMILY__NONE;
}

/* The name of the family offered for this number; null when none was. */
static inline const char* sys__silicon_family__spelling(sys__silicon_family__id family) {
    const sys__silicon_family* p = sys__silicon_family__of(family);
    return p ? p->name : 0;
}

/* The first family offered, which is what a boot that names none stands up on.
 * ⛳ ON A BUILD WITH ONE THIS IS THE ONLY ANSWER THERE IS; on a build with several, a caller that
 * cares names one. */
static inline sys__silicon_family__id sys__silicon_family__first(void) {
    return sys__silicon_family__zzprivate_first_offered;
}

/* ── sys's DOORS, EACH NAMING ITS FAMILY ───────────────────────────────────────────────────────────── */
#define SYS__SILICON__ZZPRIVATE_DOOR(FIELD, FAIL)                                                        \
    const sys__dispatcher* d = sys__silicon__zzprivate_sys_dispatcher(sys__silicon_family__of(family));          \
    if (d == 0 || d->FIELD == 0) return FAIL;

static inline bool sys__memory__allocate(sys__silicon_family__id family, void** at, size_t bytes)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__memory__allocate, false)            return d->sys__memory__allocate(at, bytes); }
static inline void sys__memory__free(sys__silicon_family__id family, void* at)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__memory__free, )                     d->sys__memory__free(at); }
static inline bool sys__memory__zero(sys__silicon_family__id family, void* at, size_t bytes)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__memory__zero, false)                return d->sys__memory__zero(at, bytes); }
static inline bool sys__memory__read(sys__silicon_family__id family, void* to, const void* from, size_t bytes)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__memory__read, false)                return d->sys__memory__read(to, from, bytes); }
static inline bool sys__memory__write(sys__silicon_family__id family, void* to, const void* from, size_t bytes)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__memory__write, false)               return d->sys__memory__write(to, from, bytes); }
static inline bool sys__device__completed(sys__silicon_family__id family)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__device__completed, false)           return d->sys__device__completed(); }
static inline bool sys__side_channel__open(sys__silicon_family__id family, void** channel)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__side_channel__open, false)          return d->sys__side_channel__open(channel); }
static inline void sys__side_channel__close(sys__silicon_family__id family, void* channel)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__side_channel__close, )              d->sys__side_channel__close(channel); }
static inline bool sys__side_channel__read(sys__silicon_family__id family, void* to, const void* from, size_t bytes,
                                           void* channel)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__side_channel__read, false)          return d->sys__side_channel__read(to, from, bytes, channel); }
static inline bool sys__side_channel__write(sys__silicon_family__id family, void* to, const void* from, size_t bytes,
                                            void* channel)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__side_channel__write, false)         return d->sys__side_channel__write(to, from, bytes, channel); }
static inline void sys__host_ram__free(sys__silicon_family__id family, void* at)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__host_ram__free, )                   d->sys__host_ram__free(at); }
static inline bool sys__host_ram__allocate_mapped(sys__silicon_family__id family, void** at, void** card_at, size_t bytes)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__host_ram__allocate_mapped, false)   return d->sys__host_ram__allocate_mapped(at, card_at, bytes); }
static inline bool sys__host_ram__register(sys__silicon_family__id family, void* at, size_t bytes, void** card_at)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__host_ram__register, false)          return d->sys__host_ram__register(at, bytes, card_at); }
static inline void sys__host_ram__unregister(sys__silicon_family__id family, void* at)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__host_ram__unregister, )             d->sys__host_ram__unregister(at); }
static inline bool sys__file__open(sys__silicon_family__id family, const char* path, uint64_t* handle)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__file__open, false)                  return d->sys__file__open(path, handle); }
static inline void sys__file__close(sys__silicon_family__id family, uint64_t handle)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__file__close, )                      d->sys__file__close(handle); }
static inline bool sys__file__read(sys__silicon_family__id family, uint64_t handle, uint64_t offset, uint64_t bytes, void* to)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__file__read, false)                  return d->sys__file__read(handle, offset, bytes, to); }
/* ⭐ DIRECT ACCESS AND MARKS — what several devices of one family need to share work without the host between
 * them. A family without the doors answers false, so a caller that needs them refuses. */
static inline bool sys__device__peer_access(sys__silicon_family__id family, uint32_t other)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__device__peer_access, false)         return d->sys__device__peer_access(other); }
static inline bool sys__mark__open(sys__silicon_family__id family, void** mark)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__mark__open, false)                  return d->sys__mark__open(mark); }
static inline void sys__mark__close(sys__silicon_family__id family, void* mark)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__mark__close, )                      d->sys__mark__close(mark); }
static inline bool sys__mark__record(sys__silicon_family__id family, void* mark)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__mark__record, false)                return d->sys__mark__record(mark); }
static inline bool sys__mark__wait(sys__silicon_family__id family, void* mark)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__mark__wait, false)                  return d->sys__mark__wait(mark); }
/* ⭐ A SIDE CHANNEL'S COPIES QUEUED, AND THEIR MARKS — what a pinned landing pad is moved through (▶ `pad.cuh`): the
 * copies run while the caller fills the next chunk, and a mark says when a chunk may be filled again. */
static inline bool sys__side_channel__write_queued(sys__silicon_family__id family, void* to, const void* from, size_t bytes,
                                                   void* channel)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__side_channel__write_queued, false)  return d->sys__side_channel__write_queued(to, from, bytes, channel); }
static inline bool sys__side_channel__read_queued(sys__silicon_family__id family, void* to, const void* from, size_t bytes,
                                                  void* channel)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__side_channel__read_queued, false)   return d->sys__side_channel__read_queued(to, from, bytes, channel); }
static inline bool sys__side_channel__mark_record(sys__silicon_family__id family, void* mark, void* channel)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__side_channel__mark_record, false)   return d->sys__side_channel__mark_record(mark, channel); }
static inline bool sys__mark__reached(sys__silicon_family__id family, void* mark)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__mark__reached, false)               return d->sys__mark__reached(mark); }

/* ⭐ A CARD'S MEMORY AS REGIONS (v4 part 3, R2): what a region of the bound card is made of, and the wait its release
 * makes. A family without them answers false: no card regions there. */
static inline bool sys__memory__card_room(sys__silicon_family__id family, uint64_t* free_bytes, uint64_t* total_bytes,
                                          uint64_t* piece_most, uint64_t* alignment)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__memory__card_room, false)           return d->sys__memory__card_room(free_bytes, total_bytes, piece_most, alignment); }
static inline bool sys__device__idle(sys__silicon_family__id family)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__device__idle, false)                return d->sys__device__idle(); }
/* ⭐ THE BOUND DEVICE'S STEPS (v4 part 3, M4): a mark after what is queued, numbered; the last reached, asked without
 * waiting; one waited for — what the late releaser frees a card region by (▶ `cpu/region.cuh`). False where a family
 * has no marks. */
static inline bool sys__step__mark(sys__silicon_family__id family, uint64_t* step)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__step__mark, false)                  return d->sys__step__mark(step); }
static inline bool sys__step__completed(sys__silicon_family__id family, uint64_t* step)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__step__completed, false)             return d->sys__step__completed(step); }
static inline bool sys__step__wait(sys__silicon_family__id family, uint64_t step)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__step__wait, false)                  return d->sys__step__wait(step); }
/* ⭐ THE CALLING THREAD'S QUEUED WORD (▶ `sys__release_defer`): set by the family whenever it queues work on a card; null
 * where it queues none. */
static inline uint32_t* sys__device__queued_word(sys__silicon_family__id family)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__device__queued_word, 0)             return d->sys__device__queued_word(); }

/* How many devices of a family this machine has, as its family counts them; zero with no family. */
static inline uint32_t sys__device__count(sys__silicon_family__id family)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__device__count, 0u)                  return d->sys__device__count(); }
/* ⭐ WHAT A WORKER DOES FIRST: make device `index` of `family` the calling thread's. Every operation it
 * then makes on that family goes to that device, and no other worker's. */
static inline bool sys__device__bind(sys__silicon_family__id family, uint32_t index)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__device__bind, false)                return d->sys__device__bind(index) == 1u; }
/* The device of `family` the calling thread is on, or `0xFFFFFFFF` with no family or no answer. */
static inline uint32_t sys__device__bound(sys__silicon_family__id family)
    { SYS__SILICON__ZZPRIVATE_DOOR(sys__device__bound, 0xFFFFFFFFu)         return d->sys__device__bound(); }
#undef SYS__SILICON__ZZPRIVATE_DOOR

/* ⭐ A PACKAGE'S DOOR TABLE ON A FAMILY — or nothing, with no family for it or no table for that package.
 * Untyped here, because `sys` names no other package's doors; the package reads it as its own type, and
 * checks the table's first word — its size — before trusting any door past it. */
static inline const void* sys__silicon__package_dispatcher(sys__silicon_family__id family, uint64_t package_id) {
    return sys__silicon__zzprivate_dispatcher_in(sys__silicon_family__of(family), package_id);
}

#endif /* SILVANN__PACKAGES_SYS_CPU_SILICON_SILICON_FAMILY_CUH */
