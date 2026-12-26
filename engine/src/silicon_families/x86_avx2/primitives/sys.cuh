#ifndef SILVANN__SILICON_FAMILIES_X86_AVX2_PRIMITIVES_SYS_CUH
#define SILVANN__SILICON_FAMILIES_X86_AVX2_PRIMITIVES_SYS_CUH
/* ══ sys's DOORS ON THE CPU — ITS OWN MEMORY, AT THE ADDRESS THE PROGRAM HAS ═════════════════════════════
 * The same answers as the host family's (`host/sys.cuh`), because the memory is the same: the program and
 * this "card" share one address space, so a copy is a copy, a registration answers the address itself, and
 * a launch has finished by the time it returns (`pool.cuh`). What differs is the device: there is one, and
 * it is only there when the processors have what this family's bodies were compiled for. */
#include "../../../packages/sys/cpu/silicon/file.cuh"   /* opening and reading a file, written once for every family */
#include "../../../operating_systems/os.cuh"   /* threads, locks, conditions and pages: the system's */
#include <stdlib.h>
#include <string.h>
#include "../../../packages/sys/cpu/silicon/silicon_family.cuh"   /* the table it offers itself into */
#include "../../roster.cuh"                                       /* its number */
#include "pool.cuh"                                               /* the threads a launch runs on */

/* ⛳ SIXTY-FOUR-BYTE ALIGNED, so a row the bodies load eight or thirty-two bytes at a time starts on a line.
 * ⭐ AND ON THE DEVICE'S NODE: on a socket device the memory is mapped fresh and bound to that node before
 *   anything touches it, so its pages land there whichever thread fills them — the expert loader's readers are
 *   not pinned. On the whole machine it is the process's memory, as it always was, unless it is large. Where the
 *   system binds nothing, the device's own threads write it (▶ `x86_avx2__zzprivate_unplaced`).
 * A header just before the address says which of the two it was, and how much was mapped. */
typedef struct x86_avx2__held {
    uint64_t offset;                           /* a guarded allocation's: its mapping starts this far before the address */
    uint64_t mapped;                           /* the bytes mapped for it, or 0: it came from the process's heap */
    uint64_t bytes;                            /* the bytes asked for */
} x86_avx2__held;
#define X86_AVX2__ZZPRIVATE_PAGE 4096u
/* ⭐ A LARGE ALLOCATION IS MAPPED ON THE WHOLE MACHINE TOO (`sys_os__memory__map`, nothing reserved behind it), its
 *   pages page-aligned, so that they can be interleaved over the nodes or bound to one (below). */
#define X86_AVX2__ZZPRIVATE_LARGE (1ull << 30)
#define X86_AVX2__ZZPRIVATE_GUARDED (1ull << 63)   /* in `mapped`: the allocation sits between two guard pages */
/* ⭐ WHERE THE SYSTEM PLACES NO PAGE BY NODE — a container whose seccomp filter refuses `mbind`, a kernel without NUMA
 *   (▶ `sys_os__memory__policy_refused`): each page is on the node of the thread that first touches it.
 *   A socket device keeps its mapping unbound, and from the first such refusal the large writes and fills into any
 *   device of this family run on that device's own pool, its threads pinned to its node's cores: a socket's memory is
 *   still its node's, and the whole machine's is spread over its threads' nodes a block of the write each, where the
 *   loader's thread alone puts every page on its own node (`MEASURED` on a vast.ai 2x A40 whose container refuses
 *   `mbind`: GLM's 142 GB of experts written to the whole machine's device all on node 0 —
 *   measurements/2026-11-10_nn140_2xa40.md ⑤). A file read straight into it lands where the reading thread runs. Said
 *   once, on the standard error. A node that truly lacks the memory still fails the allocation. */
static int x86_avx2__zzprivate_unplaced = 0;
static inline void x86_avx2__zzprivate_refused(const char* call) {
    if (__atomic_exchange_n(&x86_avx2__zzprivate_unplaced, 1, __ATOMIC_ACQ_REL) == 0)
        fprintf(stderr, "x86_avx2: the system refused %s (mbind: a container's seccomp filter, or a kernel without NUMA); "
                        "memory is placed where it is first touched, a device's large writes by its own threads\n", call);
}
/* A write or a fill this large goes to the pool when nothing is bound; one smaller is placed by its caller's thread */
#define X86_AVX2__ZZPRIVATE_PLACED_LEAST (1u << 20)
#define X86_AVX2__ZZPRIVATE_PLACED_PIECE (64u * 1024u)
typedef struct x86_avx2__placed_call {
    uint8_t*       to;
    const uint8_t* from;                       /* 0: a fill with zeros */
    size_t         bytes;
    size_t         piece;
} x86_avx2__placed_call;
static void x86_avx2__zzprivate_placed_block(void* a) {
    const x86_avx2__placed_call* c = (const x86_avx2__placed_call*)a;
    const size_t lo = (size_t)x86_avx2__zzpackage_block * c->piece;
    if (lo >= c->bytes) return;
    const size_t n = c->bytes - lo < c->piece ? c->bytes - lo : c->piece;
    if (c->from != 0) memcpy(c->to + lo, c->from + lo, n);
    else memset(c->to + lo, 0, n);
}
/* Whether the write (or the fill, `from` 0) ran on the calling thread's device's pool: only where nothing is bound, it is
 * large, and its two ranges do not overlap — an overlapping move stays one `memmove` */
static inline bool x86_avx2__zzprivate_placed_write(void* to, const void* from, size_t bytes) {
    if (!__atomic_load_n(&x86_avx2__zzprivate_unplaced, __ATOMIC_ACQUIRE) || bytes < X86_AVX2__ZZPRIVATE_PLACED_LEAST) return false;
    const uintptr_t t = (uintptr_t)to, f = (uintptr_t)from;
    if (from != 0 && t < f + bytes && f < t + bytes) return false;
    const uint32_t threads = x86_avx2__zzpackage_threads();
    if (threads < 2u) return false;
    const size_t pages = (bytes + X86_AVX2__ZZPRIVATE_PAGE - 1u) / X86_AVX2__ZZPRIVATE_PAGE;
    size_t piece = (pages + threads - 1u) / threads * X86_AVX2__ZZPRIVATE_PAGE;
    if (piece < X86_AVX2__ZZPRIVATE_PLACED_PIECE) piece = X86_AVX2__ZZPRIVATE_PLACED_PIECE;
    x86_avx2__placed_call c = { (uint8_t*)to, (const uint8_t*)from, bytes, piece };
    x86_avx2__zzpackage_run((uint32_t)((bytes + piece - 1u) / piece), x86_avx2__zzprivate_placed_block, &c);
    return true;
}
/* ══ ⭐ fastGEMMint8's STAGED LEVELS (NN-314) ══════════════════════════════════════════════════════════════════════════
 * A tq8 matrix the int8 doors read is staged the first time they read it: its codes as their int8 levels, `round(127 ·
 *   level)`, a byte a code (▶ overrides/int8.cuh), kept beside the codes, which every other door goes on reading. A copy is
 *   the matrix's while its codes are: one whose bytes are freed, written, zeroed, read into from a file or unregistered is
 *   dropped, so an address handed out again is staged afresh (the card families read stale levels from a reused address
 *   before their copies were dropped). One lock guards the table; the count and the span of the copies' codes are read
 *   without it only to pass over a write that meets none of them. */
typedef struct x86_avx2__levels_copy {
    uint64_t codes, bytes, columns;                     /* the codes it was staged from: `bytes` of rows of `columns` codes */
    int8_t* levels;                                     /* their int8 levels, the same layout */
} x86_avx2__levels_copy;
#define X86_AVX2__ZZPACKAGE_LEVELS_MOST 8192u
static x86_avx2__levels_copy x86_avx2__zzpackage_levels[X86_AVX2__ZZPACKAGE_LEVELS_MOST];
static uint32_t x86_avx2__zzpackage_levels_count = 0u;
static uint64_t x86_avx2__zzpackage_levels_bytes = 0u;            /* the copies' bytes, all told */
static uint64_t x86_avx2__zzprivate_levels_low = ~0ull;      /* the span of their codes: its first byte */
static uint64_t x86_avx2__zzprivate_levels_high = 0u;        /* ...and past its last */
static sys_os__lock x86_avx2__zzpackage_levels_lock = SYS_OS__LOCK_INIT;
static inline void x86_avx2__zzprivate_release(void* at);
/* The span recounted from the copies left. The caller holds the lock. */
static inline void x86_avx2__zzprivate_levels_span(void) {
    uint64_t low = ~0ull, high = 0u;
    for (uint32_t i = 0u; i < x86_avx2__zzpackage_levels_count; ++i) {
        const x86_avx2__levels_copy* c = &x86_avx2__zzpackage_levels[i];
        if (c->codes < low) low = c->codes;
        if (c->codes + c->bytes > high) high = c->codes + c->bytes;
    }
    __atomic_store_n(&x86_avx2__zzprivate_levels_low, low, __ATOMIC_RELEASE);
    __atomic_store_n(&x86_avx2__zzprivate_levels_high, high, __ATOMIC_RELEASE);
}
/* Every copy whose codes meet the bytes `from … from + bytes` dropped; their levels freed once the lock is given back, a
 *   round of at most 64 at a time. */
static inline void x86_avx2__zzpackage_levels_drop(uint64_t from, uint64_t bytes) {
    if (bytes == 0u || __atomic_load_n(&x86_avx2__zzpackage_levels_count, __ATOMIC_ACQUIRE) == 0u
     || from >= __atomic_load_n(&x86_avx2__zzprivate_levels_high, __ATOMIC_ACQUIRE)
     || from + bytes <= __atomic_load_n(&x86_avx2__zzprivate_levels_low, __ATOMIC_ACQUIRE)) return;
    for (;;) {
        int8_t* freed[64];
        uint32_t n = 0u, kept = 0u;
        sys_os__lock__take(&x86_avx2__zzpackage_levels_lock);
        for (uint32_t i = 0u; i < x86_avx2__zzpackage_levels_count; ++i) {
            const x86_avx2__levels_copy c = x86_avx2__zzpackage_levels[i];
            if (n < 64u && c.codes < from + bytes && from < c.codes + c.bytes) {
                freed[n++] = c.levels;
                x86_avx2__zzpackage_levels_bytes -= c.bytes;
            } else {
                x86_avx2__zzpackage_levels[kept++] = c;
            }
        }
        __atomic_store_n(&x86_avx2__zzpackage_levels_count, kept, __ATOMIC_RELEASE);
        x86_avx2__zzprivate_levels_span();
        sys_os__lock__give(&x86_avx2__zzpackage_levels_lock);
        for (uint32_t i = 0u; i < n; ++i) x86_avx2__zzprivate_release(freed[i]);
        if (n < 64u) return;
    }
}
/* A copy holding the rows of `columns` codes at `codes … codes + bytes`: its levels for them, or none. */
static inline const int8_t* x86_avx2__zzpackage_levels_find(uint64_t codes, uint64_t bytes, uint64_t columns) {
    if (__atomic_load_n(&x86_avx2__zzpackage_levels_count, __ATOMIC_ACQUIRE) == 0u) return 0;
    const int8_t* found = 0;
    sys_os__lock__take(&x86_avx2__zzpackage_levels_lock);
    for (uint32_t i = 0u; i < x86_avx2__zzpackage_levels_count && found == 0; ++i) {
        const x86_avx2__levels_copy* c = &x86_avx2__zzpackage_levels[i];
        if (c->columns == columns && c->codes <= codes && codes + bytes <= c->codes + c->bytes && (codes - c->codes) % columns == 0u)
            found = c->levels + (codes - c->codes);
    }
    sys_os__lock__give(&x86_avx2__zzpackage_levels_lock);
    return found;
}
/* A copy just staged, into the table: its levels, or — where another thread staged the same rows first, or the table is full —
 *   the ones to read, the new copy freed. */
static inline const int8_t* x86_avx2__zzpackage_levels_add(uint64_t codes, uint64_t bytes, uint64_t columns, int8_t* levels) {
    const int8_t* found = 0;
    bool kept = false;
    sys_os__lock__take(&x86_avx2__zzpackage_levels_lock);
    for (uint32_t i = 0u; i < x86_avx2__zzpackage_levels_count && found == 0; ++i) {
        const x86_avx2__levels_copy* c = &x86_avx2__zzpackage_levels[i];
        if (c->columns == columns && c->codes <= codes && codes + bytes <= c->codes + c->bytes && (codes - c->codes) % columns == 0u)
            found = c->levels + (codes - c->codes);
    }
    if (found == 0 && x86_avx2__zzpackage_levels_count < X86_AVX2__ZZPACKAGE_LEVELS_MOST) {
        x86_avx2__levels_copy c = { codes, bytes, columns, levels };
        x86_avx2__zzpackage_levels[x86_avx2__zzpackage_levels_count] = c;
        __atomic_store_n(&x86_avx2__zzpackage_levels_count, x86_avx2__zzpackage_levels_count + 1u, __ATOMIC_RELEASE);
        x86_avx2__zzpackage_levels_bytes += bytes;
        x86_avx2__zzprivate_levels_span();
        found = levels; kept = true;
    }
    sys_os__lock__give(&x86_avx2__zzpackage_levels_lock);
    if (!kept) x86_avx2__zzprivate_release(levels);
    return found;
}
/* ⭐ THE HOST'S BUFFERS REGISTERED, by their bytes, so the copies staged from one are dropped when it is unregistered: a few
 *   thousand registrations at the most (the models' tiers register their slabs once); past that, an unregistration drops
 *   every copy. */
#define X86_AVX2__ZZPRIVATE_REGISTERED_MOST 4096u
static uint64_t x86_avx2__zzprivate_registered[X86_AVX2__ZZPRIVATE_REGISTERED_MOST][2];
static uint32_t x86_avx2__zzprivate_registered_count = 0u;
static bool x86_avx2__zzprivate_registered_lost = false;           /* one was not kept */
static sys_os__lock x86_avx2__zzprivate_registered_lock = SYS_OS__LOCK_INIT;
static inline bool sys_x86_avx2__memory__allocate(void** at, size_t bytes) {
    if (at == 0) return false;
    *at = 0;
    if (bytes == 0u) bytes = 64u;
    const int node = x86_avx2__zzpackage_node_of(x86_avx2__zzpackage_device);
    if (node < 0 && bytes < X86_AVX2__ZZPRIVATE_LARGE) {
        void* base = sys_os__memory__aligned(64u, bytes + 64u);
        if (base == 0) return false;
        /* ⛔ the header just before the address, where `sys_x86_avx2__memory__free` reads it — not at `base`. Written at `base`
         *   (until 2026-10-07), free read 16 bytes nobody wrote: zero by luck freed it right, anything else munmapped a
         *   garbage length of the process's heap at `at - 4096` — a later large allocation then mapped into the hole,
         *   overlapping live heap, and glibc aborted on a buffer nobody had overrun (`free(): invalid pointer`). */
        x86_avx2__held* h = (x86_avx2__held*)((uint8_t*)base + 64u - sizeof *h);
        h->mapped = 0u; h->bytes = bytes;
        *at = (uint8_t*)base + 64u;
        return true;
    }
    const size_t mapped = (bytes + 2u * X86_AVX2__ZZPRIVATE_PAGE - 1u) / X86_AVX2__ZZPRIVATE_PAGE * X86_AVX2__ZZPRIVATE_PAGE;
    void* base = sys_os__memory__map(mapped);
    if (base == 0) return false;
    /* ⭐ THE WHOLE MACHINE'S LARGE MEMORY INTERLEAVED OVER ITS NODES, a page a node in turn: its threads are on every
     *   socket and each reads the rows its block was given, so a matrix spread evenly draws on every node's memory
     *   controllers at once, where pages left where they were first touched drew unevenly (14 GiB and 22 on this box).
     *   `MEASURED`, the 35B on the CPU alone, node03's two sockets, five pairs: 90.3 ms a token (median) -> 80.9, every
     *   pair faster. A socket device is bound to its own node instead (below). */
    if (node < 0 && x86_avx2__zzpackage_devices() > 2u) {
        int interleave = 1;
        unsigned long all[X86_AVX2__ZZPRIVATE_NODES / (8 * sizeof(unsigned long))] = {0};
        for (uint32_t k = 1u; k < x86_avx2__zzpackage_devices(); ++k) {
            const int n = x86_avx2__zzpackage_node_of(k);
            all[n / (8 * sizeof(unsigned long))] |= 1ul << (n % (8 * sizeof(unsigned long)));
        }
        /* best effort: a refusal leaves the pages where they are first touched, and is said */
        if (interleave && !sys_os__memory__interleave(base, mapped, all, (unsigned long)X86_AVX2__ZZPRIVATE_NODES + 1ul)
            && sys_os__memory__policy_refused())
            x86_avx2__zzprivate_refused("to interleave the whole machine's memory over its nodes");
    }
    x86_avx2__held* h = (x86_avx2__held*)((uint8_t*)base + X86_AVX2__ZZPRIVATE_PAGE - sizeof *h);
    if (node < 0) {
        h->mapped = mapped; h->bytes = bytes;
        *at = (uint8_t*)base + X86_AVX2__ZZPRIVATE_PAGE;
        return true;
    }
    unsigned long mask[X86_AVX2__ZZPRIVATE_NODES / (8 * sizeof(unsigned long))] = {0};
    mask[node / (8 * sizeof(unsigned long))] = 1ul << (node % (8 * sizeof(unsigned long)));
    /* bound: the node, and no other — a page that cannot be had there is a failed allocation, not a far one. Where the
     *   system refuses the call itself, the mapping is kept unbound, for the device's own threads to write */
    if (!sys_os__memory__bind(base, mapped, mask, (unsigned long)X86_AVX2__ZZPRIVATE_NODES + 1ul)) {
        if (!sys_os__memory__policy_refused()) {
            sys_os__memory__unmap(base, mapped);
            return false;
        }
        x86_avx2__zzprivate_refused("to bind a socket's memory to its node");
    }
    h->mapped = mapped; h->bytes = bytes;
    *at = (uint8_t*)base + X86_AVX2__ZZPRIVATE_PAGE;
    return true;
}
static inline void sys_x86_avx2__memory__free(void* at) {
    if (at == 0) return;
    x86_avx2__zzpackage_levels_drop((uint64_t)(uintptr_t)at, ((const x86_avx2__held*)((uint8_t*)at - sizeof(x86_avx2__held)))->bytes);
    x86_avx2__zzprivate_release(at);
}
/* An allocation given back, nothing else asked: the staged levels' own, and the end of every free. */
static inline void x86_avx2__zzprivate_release(void* at) {
    if (at == 0) return;
    const x86_avx2__held* h = (const x86_avx2__held*)((uint8_t*)at - sizeof(x86_avx2__held));
    if (h->mapped & X86_AVX2__ZZPRIVATE_GUARDED) {
        uint8_t* base = (uint8_t*)at - h->offset;
        const size_t bytes = h->mapped & ~X86_AVX2__ZZPRIVATE_GUARDED;
        sys_os__memory__unmap(base, bytes);
    } else if (h->mapped != 0u) {
        uint8_t* base = (uint8_t*)at - X86_AVX2__ZZPRIVATE_PAGE;
        const size_t bytes = h->mapped;
        sys_os__memory__unmap(base, bytes);
    } else {
        sys_os__memory__aligned_free((uint8_t*)at - 64u);
    }
}
static inline bool sys_x86_avx2__memory__zero(void* at, size_t bytes) {
    if (at == 0) return false;
    x86_avx2__zzpackage_levels_drop((uint64_t)(uintptr_t)at, bytes);
    if (!x86_avx2__zzprivate_placed_write(at, 0, bytes)) memset(at, 0, bytes);
    return true;
}
static inline bool sys_x86_avx2__memory__read(void* to, const void* from, size_t bytes) {
    if (to == 0 || from == 0) return false;
    memmove(to, from, bytes);
    return true;
}
static inline bool sys_x86_avx2__memory__write(void* to, const void* from, size_t bytes) {
    if (to == 0 || from == 0) return false;
    x86_avx2__zzpackage_levels_drop((uint64_t)(uintptr_t)to, bytes);
    if (!x86_avx2__zzprivate_placed_write(to, from, bytes)) memmove(to, from, bytes);
    return true;
}
/* Every launch has returned by the time anything can ask. */
static inline bool sys_x86_avx2__device__completed(void) { return true; }
static inline bool sys_x86_avx2__side_channel__open(void** channel) {
    if (channel == 0) return false;
    *channel = (void*)&sys_x86_avx2__device__completed;   /* a stable, non-null, never-dereferenced token */
    return true;
}
static inline void sys_x86_avx2__side_channel__close(void* channel) { (void)channel; }
static inline bool sys_x86_avx2__side_channel__read(void* to, const void* from, size_t bytes, void* channel) {
    (void)channel;
    const bool ok = sys_x86_avx2__memory__read(to, from, bytes);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return ok;
}
static inline bool sys_x86_avx2__side_channel__write(void* to, const void* from, size_t bytes, void* channel) {
    (void)channel;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    return sys_x86_avx2__memory__write(to, from, bytes);
}
static inline bool sys_x86_avx2__host_ram__allocate_mapped(void** at, void** card_at, size_t bytes) {
    if (!sys_x86_avx2__memory__allocate(at, bytes)) return false;
    *card_at = *at;
    return true;
}
static inline void sys_x86_avx2__host_ram__free(void* at) { sys_x86_avx2__memory__free(at); }
static inline bool sys_x86_avx2__host_ram__register(void* at, size_t bytes, void** card_at) {
    *card_at = at;
    if (at == 0) return false;
    sys_os__lock__take(&x86_avx2__zzprivate_registered_lock);
    if (x86_avx2__zzprivate_registered_count < X86_AVX2__ZZPRIVATE_REGISTERED_MOST) {
        x86_avx2__zzprivate_registered[x86_avx2__zzprivate_registered_count][0] = (uint64_t)(uintptr_t)at;
        x86_avx2__zzprivate_registered[x86_avx2__zzprivate_registered_count++][1] = bytes;
    } else {
        x86_avx2__zzprivate_registered_lost = true;
    }
    sys_os__lock__give(&x86_avx2__zzprivate_registered_lock);
    return true;
}
/* The copies staged from a buffer dropped as it is unregistered: its bytes as registered, or every copy where it was not kept. */
static inline void sys_x86_avx2__host_ram__unregister(void* at) {
    if (at == 0) return;
    uint64_t bytes = 0u;
    bool lost = false;
    sys_os__lock__take(&x86_avx2__zzprivate_registered_lock);
    for (uint32_t i = 0u; i < x86_avx2__zzprivate_registered_count; ++i)
        if (x86_avx2__zzprivate_registered[i][0] == (uint64_t)(uintptr_t)at) {
            bytes = x86_avx2__zzprivate_registered[i][1];
            x86_avx2__zzprivate_registered[i][0] = x86_avx2__zzprivate_registered[x86_avx2__zzprivate_registered_count - 1u][0];
            x86_avx2__zzprivate_registered[i][1] = x86_avx2__zzprivate_registered[x86_avx2__zzprivate_registered_count - 1u][1];
            --x86_avx2__zzprivate_registered_count;
            break;
        }
    lost = bytes == 0u && x86_avx2__zzprivate_registered_lost;
    sys_os__lock__give(&x86_avx2__zzprivate_registered_lock);
    if (lost) x86_avx2__zzpackage_levels_drop(0u, ~0ull);
    else x86_avx2__zzpackage_levels_drop((uint64_t)(uintptr_t)at, bytes);
}

/* ── THE DEVICE: one, when the processors can run what this family was built for ─────────────────── */
#ifndef X86_AVX2__NEEDS_AVX2
#define X86_AVX2__NEEDS_AVX2 1                    /* x86_base, built from these primitives for any x86-64-v2, says 0 */
#endif
static inline bool x86_avx2__zzprivate_capable(void) {
    __builtin_cpu_init();
#if X86_AVX2__NEEDS_AVX2
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return __builtin_cpu_supports("sse4.2") && __builtin_cpu_supports("popcnt");
#endif
}
/* ⭐ Device 0 is the whole machine; with more than one NUMA node, device 1 + s is node s alone (`pool.cuh`). */
static inline uint32_t sys_x86_avx2__device__count(void) { return x86_avx2__zzprivate_capable() ? x86_avx2__zzpackage_devices() : 0u; }
/* Binding a device stands its pool up, so its size is decided by the worker that will use it. */
static inline uint32_t sys_x86_avx2__device__bind(uint32_t index) {
    if (!x86_avx2__zzprivate_capable() || index >= x86_avx2__zzpackage_devices()) return 0u;
    x86_avx2__zzpackage_bind(index);
    return 1u;
}
static inline uint32_t sys_x86_avx2__device__bound(void) { return x86_avx2__zzprivate_capable() ? x86_avx2__zzpackage_device : 0xFFFFFFFFu; }

/* ── A FILE, INTO THIS FAMILY'S MEMORY — ⚖ *"sys door"*. ▶ `sys/cpu/silicon/file.cuh`. The memory is the program's, so the bytes go straight in. */
static inline bool sys_x86_avx2__file__open(const char* path, uint64_t* handle) { return sys_base__file__open(path, handle); }
static inline void sys_x86_avx2__file__close(uint64_t handle) { sys_base__file__close(handle); }
static inline bool sys_x86_avx2__file__read(uint64_t handle, uint64_t offset, uint64_t bytes, void* to) {
    x86_avx2__zzpackage_levels_drop((uint64_t)(uintptr_t)to, bytes);
    return sys_base__file__read(handle, offset, bytes, to);
}

/* ── DIRECT ACCESS AND MARKS — every device of this family is RAM of the one machine, which each socket's
 * cores read and write, and a launch is done when the call that asked returns, so there is nothing to wait for. */
static inline bool sys_x86_avx2__device__peer_access(uint32_t other) { return other < sys_x86_avx2__device__count(); }
static inline bool sys_x86_avx2__mark__open(void** mark) {
    if (mark == 0) return false;
    *mark = (void*)&sys_x86_avx2__device__completed;   /* a stable, non-null, never-dereferenced token */
    return true;
}
static inline void sys_x86_avx2__mark__close(void* mark) { (void)mark; }
static inline bool sys_x86_avx2__mark__record(void* mark) { return mark != 0; }
static inline bool sys_x86_avx2__mark__wait(void* mark) { return mark != 0; }
/* A queued copy is done when the call returns, so a mark is reached as soon as it is recorded. */
static inline bool sys_x86_avx2__side_channel__write_queued(void* to, const void* from, size_t bytes, void* channel) {
    return sys_x86_avx2__side_channel__write(to, from, bytes, channel);
}
static inline bool sys_x86_avx2__side_channel__read_queued(void* to, const void* from, size_t bytes, void* channel) {
    return sys_x86_avx2__side_channel__read(to, from, bytes, channel);
}
static inline bool sys_x86_avx2__side_channel__mark_record(void* mark, void* channel) { (void)channel; return mark != 0; }
static inline bool sys_x86_avx2__mark__reached(void* mark) { return mark != 0; }

/* ── A CARD'S MEMORY AS REGIONS (v4 part 3, R2): none here — this family computes on the processors, whose memory is the
 * host's regions — so a card's region is refused (MECL); and its work is done when the call that asked returns. */
static inline bool sys_x86_avx2__memory__card_room(uint64_t* free_bytes, uint64_t* total_bytes, uint64_t* piece_most,
                                             uint64_t* alignment) {
    (void)free_bytes; (void)total_bytes; (void)piece_most; (void)alignment;
    return false;
}
static inline bool sys_x86_avx2__device__idle(void) { return true; }
/* No steps: a launch here is done when the call that asked for it returns, so nothing waits to be released. */
static inline bool sys_x86_avx2__step__mark(uint64_t* step) { (void)step; return false; }
static inline bool sys_x86_avx2__step__completed(uint64_t* step) { (void)step; return false; }
static inline bool sys_x86_avx2__step__wait(uint64_t step) { (void)step; return true; }
/* nothing is queued: the blocks have run when the call returns (▶ sys's `sys__device__queued_word`) */
static inline uint32_t* sys_x86_avx2__device__queued_word(void) { return 0; }

#endif /* SILVANN__SILICON_FAMILIES_X86_AVX2_PRIMITIVES_SYS_CUH */
