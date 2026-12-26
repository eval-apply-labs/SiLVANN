#ifndef SILVANN__PACKAGES_SYS_CPU_SILICON_REGION_MEMORY_CUH
#define SILVANN__PACKAGES_SYS_CPU_SILICON_REGION_MEMORY_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdbool.h>
#include <stdint.h>
#include "../../../../operating_systems/os.cuh"   /* reserving, committing, placing and mapping: the system's */
#include "../../contracts/objects/memory.cuh"     /* the options a reservation is asked with */

/* ══ A REGION'S MEMORY, LAID OUT — WHAT `sys__memory__reserve` AND `sys__file__map` ARE MADE OF ═════════════════════════
 * The memory alone, with nothing of the heap: a test lays it out exactly as a region does (▶ test/src_memory_regions.py,
 * which builds a program over this file to prove the guard pages fault in a child process).
 *
 * ⭐ RESERVE, THEN COMMIT (▶ the starting sheet §5). The span and a guard page each side are reserved as address space
 * alone; the span is committed, placed on its node (or interleaved), given huge pages if asked, and populated — every
 * page backed before the reservation answers, so a shortage is a refusal here rather than the out-of-memory killer later.
 * ⭐ THE GUARDS COST NOTHING AT RUN TIME (⚖ 2026-12-22 §7.5): two pages left unmapped, set once at the reservation. A
 * kernel of a CPU family running past its operand's region faults there rather than landing in the next region. */

/* What one reservation or one file's map took: given back whole by `sys_base__region__unmap`. */
typedef struct sys_base__region_mapping {
    char*    at;        /* the span's first byte                                                         */
    uint64_t bytes;     /* the span's bytes, as the system mapped them (a reservation's rounded to pages) */
    uint64_t guard;     /* the untouchable bytes each side, 0 for none                                   */
    bool     file;      /* a file's map rather than a reservation                                        */
} sys_base__region_mapping;

/* `bytes` reserved and committed for worker `node`'s NUMA node — bound there, or interleaved over the nodes in `nodes` (a
 * bit a node, 64 at most) where the options ask — with a guard page each side when `guarded`. False where the system
 * would not: the address space, the commit, the placement on a node that lacks the memory, or the pages. A system that
 * refuses the placement call itself (a container's filter, a kernel without NUMA) leaves the pages where they are first
 * touched, and the reservation stands. */
static inline bool sys_base__region__reserve(uint64_t bytes, unsigned node, unsigned options, uint64_t nodes, bool guarded,
                                             sys_base__region_mapping* out) {
    const uint64_t page = (uint64_t)sys_os__memory__page_bytes();
    if (out == 0 || bytes == 0ull || node >= 64u || bytes > UINT64_MAX - 3u * page) return false;
    const uint64_t span = (bytes + page - 1ull) / page * page;
    const uint64_t guard = guarded ? page : 0ull;
    char* whole = (char*)sys_os__memory__reserve((size_t)(span + 2ull * guard));
    if (whole == 0) return false;
    char* at = whole + guard;
    bool ok = sys_os__memory__commit(at, (size_t)span);
    if (ok) {
        unsigned long mask[1];
        mask[0] = (options & SYS__MEMORY__OPTION_INTERLEAVE) != 0u ? (unsigned long)nodes : 1ul << node;
        const bool placed = (options & SYS__MEMORY__OPTION_INTERLEAVE) != 0u
                          ? sys_os__memory__interleave(at, (size_t)span, mask, 65ul)
                          : sys_os__memory__bind(at, (size_t)span, mask, 65ul);
        ok = placed || sys_os__memory__policy_refused();
    }
    if (ok && (options & SYS__MEMORY__OPTION_HUGE_PAGES) != 0u) (void)sys_os__memory__huge_pages(at, (size_t)span);
    if (ok) ok = sys_os__memory__populate(at, (size_t)span);
    if (!ok) {
        sys_os__memory__release(whole, (size_t)(span + 2ull * guard));
        return false;
    }
    out->at = at; out->bytes = span; out->guard = guard; out->file = false;
    return true;
}

/* `bytes` of the open file `file` from `offset` as memory, copy-on-write, a guard page each side when `guarded` (where
 * the system can place them): `*first` is the first of the asked bytes within the map, which starts at the offset
 * rounded down to the system's granularity. False where the system would not map it. */
static inline bool sys_base__region__map_file(sys_os__file file, uint64_t offset, uint64_t bytes, bool guarded,
                                              sys_base__region_mapping* out, char** first) {
    if (out == 0 || first == 0 || bytes == 0ull) return false;
    const uint64_t granularity = (uint64_t)sys_os__file__map_granularity();
    const uint64_t lead = offset % granularity;
    const uint64_t guard = guarded ? (uint64_t)sys_os__memory__page_bytes() : 0ull;
    char* at = (char*)sys_os__file__map(file, offset - lead, (size_t)(bytes + lead), (size_t)guard);
    if (at == 0) return false;
    out->at = at; out->bytes = bytes + lead; out->guard = guard; out->file = true;
    *first = at + lead;
    return true;
}

/* What one reservation or one map took, given back. */
static inline void sys_base__region__unmap(const sys_base__region_mapping* mapping) {
    if (mapping == 0 || mapping->at == 0) return;
    if (mapping->file) sys_os__file__unmap(mapping->at, (size_t)mapping->bytes, (size_t)mapping->guard);
    else sys_os__memory__release(mapping->at - mapping->guard, (size_t)(mapping->bytes + 2ull * mapping->guard));
}

#endif /* SILVANN__PACKAGES_SYS_CPU_SILICON_REGION_MEMORY_CUH */
