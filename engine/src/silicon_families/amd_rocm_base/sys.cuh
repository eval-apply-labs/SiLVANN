#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_SYS_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_SYS_CUH
/* ══ sys's DOORS — amd_rocm_base ═══════════════════════════════════════════════════════════════════
 * What `sys` asks of every family (`sys/contracts/abi/gpu.cuh`), answered for this one. Each of them
 * is a plain host function: no `__device__`, no launch, nothing that runs on the card. What runs on
 * the card is `nn.cuh`, beside it. */
/* ⛳ THE FAMILY'S OWN RUNTIME, NAMED HERE RATHER THAN INHERITED from whatever included this. */
#include "../../packages/sys/cpu/silicon/file.cuh"   /* opening and reading a file, written once for every family */
#include <hip/hip_runtime.h>
/* the out-of-line mark the sources write (▶ `environment.cuh`, the host's): here the device compiler's own */
#define SYS__NOINLINE __noinline__
#include <stddef.h>
#include <stdlib.h>
#include <stdint.h>
/* which cards are this family's: the family built from this source says, before it includes this —
 *   `AMD_ROCM_BASE__TAKES(card)` its own `includes` (▶ amd_rocm6_wave64/unit.cuh, amd_rocm10/unit.cuh) */
#ifndef AMD_ROCM_BASE__TAKES
#error "a family built from amd_rocm_base names its cards: define AMD_ROCM_BASE__TAKES(card) before this file"
#endif
/* ⭐ THE CALLING THREAD'S QUEUED WORD (⚖ 2026-12-24, ▶ sys's `sys__release_defer`): set whenever this family queues work on
 *   a card for the calling thread — a launch, a fill, a copy queued — so the verb that called knows it returned before the
 *   card did its work; the engine clears it. A thread's, as a launch is the calling thread's. */
static __thread uint32_t amd_rocm_base__zzpackage_queued = 0u;
static inline uint32_t* sys_amd_rocm_base__device__queued_word(void) { return &amd_rocm_base__zzpackage_queued; }


static inline bool sys_amd_rocm_base__memory__allocate(void** at, size_t bytes) {
    if (hipMalloc(at, bytes) != hipSuccess) return false;
    return true;
}
/* ⭐ NN-290's MEASUREMENT OF THE 64-ROW BLOCKS (`SILVANN_NN290_BLOCKED=1`, ⚖ 2026-12-18 *"go with 64-row blocks and L=64,
 *   do the measurement branch"*): a matrix the GEMV doors read is re-laid on the card the first time they read it — its
 *   codes in blocks of 64 rows, unit by unit (▶ overrides/turboquant.cuh) — and the copy kept beside the row-major one,
 *   which every other door goes on reading. A copy is the matrix's while its codes are: one whose bytes are freed or
 *   written again is dropped (`…_blocked_drop`), so an address handed out again is re-laid afresh. The table is guarded
 *   by a lock taken with atomics: the side channels write from the loader's threads. */
typedef struct amd_rocm_base__blocked_copy {
    uint64_t codes, bytes, rows, columns, d;            /* the row-major matrix: its codes, their bytes, its shape */
    int device;
    void* blocked;                                      /* its copy in blocks of 64 rows */
    uint64_t blocked_bytes;
} amd_rocm_base__blocked_copy;
#define AMD_ROCM_BASE__ZZPACKAGE_BLOCKED_MOST 8192u
static amd_rocm_base__blocked_copy amd_rocm_base__zzpackage_blocked[AMD_ROCM_BASE__ZZPACKAGE_BLOCKED_MOST];
static uint32_t amd_rocm_base__zzpackage_blocked_count = 0u;
static uint64_t amd_rocm_base__zzpackage_blocked_bytes = 0u;      /* the copies' bytes on the cards, all told */
static volatile int amd_rocm_base__zzpackage_blocked_lock = 0;
static inline void amd_rocm_base__zzpackage_blocked_take(void) {
    while (__atomic_exchange_n(&amd_rocm_base__zzpackage_blocked_lock, 1, __ATOMIC_ACQUIRE) != 0) {}
}
static inline void amd_rocm_base__zzpackage_blocked_give(void) { __atomic_store_n(&amd_rocm_base__zzpackage_blocked_lock, 0, __ATOMIC_RELEASE); }
/* ⭐ fastGEMMint8's STAGED LEVELS (NN-314): a tq8 matrix the int8 doors read is staged on the card the first time they read it —
 *   its codes as their int8 levels, `round(127 · level)`, a byte a code (▶ overrides/int8.cuh) — and the copy kept beside the
 *   codes, which every other door goes on reading. A copy is the matrix's while its codes are: one whose bytes are freed or
 *   written again is dropped with the 64-row blocks' copies (`…_blocked_drop`), so an address handed out again is staged
 *   afresh (the B70 read stale levels from a reused address before its copies were dropped). Guarded by the same lock. */
typedef struct amd_rocm_base__levels_copy {
    uint64_t codes, rows, columns;                      /* the tq8 matrix: its codes and its shape */
    int device;
    void* levels;                                       /* its int8 levels, `rows` × `columns` bytes */
} amd_rocm_base__levels_copy;
#define AMD_ROCM_BASE__ZZPACKAGE_LEVELS_MOST 8192u
static amd_rocm_base__levels_copy amd_rocm_base__zzpackage_levels[AMD_ROCM_BASE__ZZPACKAGE_LEVELS_MOST];
static uint32_t amd_rocm_base__zzpackage_levels_count = 0u;
static uint64_t amd_rocm_base__zzpackage_levels_bytes = 0u;      /* the copies' bytes on the cards, all told */
/* Every staged copy whose codes meet the bytes `from … from + bytes` dropped, its card memory freed once the card has run
 *   what was queued (a launch still waiting may read it). The caller holds the lock. */
static inline void amd_rocm_base__zzprivate_levels_drop(uint64_t from, uint64_t bytes) {
    uint32_t kept = 0u;
    bool waited = false;
    for (uint32_t i = 0u; i < amd_rocm_base__zzpackage_levels_count; ++i) {
        const amd_rocm_base__levels_copy c = amd_rocm_base__zzpackage_levels[i];
        if (c.codes < from + bytes && from < c.codes + c.rows * c.columns) {
            if (!waited) { (void)hipDeviceSynchronize(); waited = true; }
            (void)hipFree(c.levels);
            amd_rocm_base__zzpackage_levels_bytes -= c.rows * c.columns;
        } else {
            amd_rocm_base__zzpackage_levels[kept++] = c;
        }
    }
    amd_rocm_base__zzpackage_levels_count = kept;
}
/* Every copy whose codes meet the bytes `from … from + bytes` dropped, its card memory freed. */
static inline void amd_rocm_base__zzpackage_blocked_drop(uint64_t from, uint64_t bytes) {
    if (amd_rocm_base__zzpackage_levels_count != 0u) {
        amd_rocm_base__zzpackage_blocked_take();
        amd_rocm_base__zzprivate_levels_drop(from, bytes);
        amd_rocm_base__zzpackage_blocked_give();
    }
    if (amd_rocm_base__zzpackage_blocked_count == 0u) return;
    amd_rocm_base__zzpackage_blocked_take();
    uint32_t kept = 0u;
    for (uint32_t i = 0u; i < amd_rocm_base__zzpackage_blocked_count; ++i) {
        const amd_rocm_base__blocked_copy c = amd_rocm_base__zzpackage_blocked[i];
        if (c.codes < from + bytes && from < c.codes + c.bytes) {
            (void)hipFree(c.blocked);
            amd_rocm_base__zzpackage_blocked_bytes -= c.blocked_bytes;
        } else {
            amd_rocm_base__zzpackage_blocked[kept++] = c;
        }
    }
    amd_rocm_base__zzpackage_blocked_count = kept;
    amd_rocm_base__zzpackage_blocked_give();
}
static inline void sys_amd_rocm_base__memory__free(void* at) {
    if (!at) return;
    if (amd_rocm_base__zzpackage_blocked_count != 0u || amd_rocm_base__zzpackage_levels_count != 0u) {
        hipDeviceptr_t base = 0;
        size_t size = 0u;
        if (hipMemGetAddressRange(&base, &size, (hipDeviceptr_t)at) == hipSuccess)
            amd_rocm_base__zzpackage_blocked_drop((uint64_t)(uintptr_t)base, (uint64_t)size);
    }
    (void)hipFree(at);
}
static inline bool sys_amd_rocm_base__memory__zero(void* at, size_t bytes) {
    amd_rocm_base__zzpackage_queued = 1u;
    return hipMemset(at, 0, bytes) == hipSuccess;
}

static inline bool sys_amd_rocm_base__memory__read(void* to, const void* from, size_t bytes) {
    return hipMemcpy(to, from, bytes, hipMemcpyDeviceToHost) == hipSuccess;
}

static inline bool sys_amd_rocm_base__memory__write(void* to, const void* from, size_t bytes) {
    amd_rocm_base__zzpackage_blocked_drop((uint64_t)(uintptr_t)to, (uint64_t)bytes);
    return hipMemcpy(to, from, bytes, hipMemcpyHostToDevice) == hipSuccess;
}

/* ⛳ THE CALLER'S WORK, NOT THE DEVICE'S: every kernel nn launches goes on stream 0, and "every operation I asked for has
 * finished" is that stream drained. A side channel's copy is waited for by the thread that issued it (`side_memory_*`), so
 * waiting for the whole device here waited for other threads' copies too — `MEASURED` 2026-10-03 on GLM's card tier
 * (NN-48): each MoE layer's router read stalled behind the promotions on the loader's channels, ~2.5 ms a promotion. */
/* ⭐ A LAUNCH THE RUNTIME REFUSED IS REMEMBERED UNTIL ITS DEVICE IS WAITED FOR (⚖ 2026-11-19, the code review's row 4).
 *   The wait after a refused launch reports nothing, and the door's output keeps the bytes it had: a program would go on
 *   over a buffer no kernel wrote. So the launch raises its device's flag, and the next `sys__device__completed` on that device
 *   answers false once, having waited: the engine raises that as a fault (`SYS__VERB_ABI__FAULT_WORK`), the program's
 *   turn ends in an error, and the machine stays up. A device's flag and not a thread's: the thread that collects a
 *   program's answer waits for each worker's device, and is not always the thread that launched there. */
#define AMD_ROCM_BASE__ZZPRIVATE_DEVICES_SEEN 64
static volatile unsigned int amd_rocm_base__zzprivate_refused[AMD_ROCM_BASE__ZZPRIVATE_DEVICES_SEEN];
static inline void amd_rocm_base__zzpackage_launch_refused(void) {
    int d = -1;
    if (hipGetDevice(&d) == hipSuccess && d >= 0 && d < AMD_ROCM_BASE__ZZPRIVATE_DEVICES_SEEN) amd_rocm_base__zzprivate_refused[d] = 1u;
}
static inline bool sys_amd_rocm_base__device__completed(void) {
    const bool waited = hipStreamSynchronize(0) == hipSuccess;
    int d = -1;
    if (hipGetDevice(&d) == hipSuccess && d >= 0 && d < AMD_ROCM_BASE__ZZPRIVATE_DEVICES_SEEN && amd_rocm_base__zzprivate_refused[d] != 0u) {
        amd_rocm_base__zzprivate_refused[d] = 0u;
        return false;
    }
    return waited;
}

/* ── ⭐ THE STEPS: WHAT THE LATE RELEASER FREES A CARD'S REGION BY (v4 part 3, M4; ▶ sys's `cpu/region.cuh`) ──────────────
 * A step is an event recorded on each queue of the bound card after what that queue holds — its compute queue (the null
 * stream every launch and copy of this family takes) and each side channel open on it — numbered from 1 a card; step k is
 * reached once every one of its events is. A card keeps its steps in a ring: `completed` asks the oldest's events with
 * `hipEventQuery`, which never waits, and moves on while they are reached; a step past the ring's room waits for the
 * oldest first. A card with more side channels open than the steps follow answers no steps (its releases wait for the
 * whole card). `MEASURED` on the MI50 (node03, measurements/2026-12-23_part3_m4_node03.md Step B): an event recorded and
 * queried after a launch costs less than a value the queue writes into mapped RAM and the host reads. */
#define AMD_ROCM_BASE__ZZPRIVATE_STEPS     64u
#define AMD_ROCM_BASE__ZZPRIVATE_CHANNELS  15u
typedef struct amd_rocm_base__card_steps {
    hipStream_t channel[AMD_ROCM_BASE__ZZPRIVATE_CHANNELS];                           /* the side channels open on it */
    unsigned    channels;
    bool        untracked;                                    /* a side channel opened past the room the steps follow */
    hipEvent_t  event[AMD_ROCM_BASE__ZZPRIVATE_STEPS][1u + AMD_ROCM_BASE__ZZPRIVATE_CHANNELS];
    unsigned    events[AMD_ROCM_BASE__ZZPRIVATE_STEPS];                           /* how many events each step recorded */
    uint64_t    marked;                                                                 /* the last step numbered */
    uint64_t    reached;                                                                /* the last step known reached */
} amd_rocm_base__card_steps;
static amd_rocm_base__card_steps amd_rocm_base__zzprivate_steps[AMD_ROCM_BASE__ZZPRIVATE_DEVICES_SEEN];
static sys_os__lock amd_rocm_base__zzprivate_steps_lock = SYS_OS__LOCK_INIT;

/* The steps of the card the calling thread is on, or 0. */
static inline amd_rocm_base__card_steps* amd_rocm_base__zzprivate_steps_here(void) {
    int d = -1;
    if (hipGetDevice(&d) != hipSuccess || d < 0 || d >= AMD_ROCM_BASE__ZZPRIVATE_DEVICES_SEEN) return 0;
    return &amd_rocm_base__zzprivate_steps[d];
}

static inline bool sys_amd_rocm_base__side_channel__open(void** channel) {
    if (hipStreamCreateWithFlags((hipStream_t*)channel, hipStreamNonBlocking) != hipSuccess) return false;
    amd_rocm_base__card_steps* s = amd_rocm_base__zzprivate_steps_here();
    if (s != 0) {
        sys_os__lock__take(&amd_rocm_base__zzprivate_steps_lock);
        if (s->channels < AMD_ROCM_BASE__ZZPRIVATE_CHANNELS) s->channel[s->channels++] = (hipStream_t)*channel;
        else s->untracked = true;
        sys_os__lock__give(&amd_rocm_base__zzprivate_steps_lock);
    }
    return true;
}

static inline void sys_amd_rocm_base__side_channel__close(void* channel) {
    if (!channel) return;
    sys_os__lock__take(&amd_rocm_base__zzprivate_steps_lock);
    for (int d = 0; d < AMD_ROCM_BASE__ZZPRIVATE_DEVICES_SEEN; ++d) {
        amd_rocm_base__card_steps* s = &amd_rocm_base__zzprivate_steps[d];
        for (unsigned i = 0u; i < s->channels; ++i)
            if (s->channel[i] == (hipStream_t)channel) { s->channel[i] = s->channel[--s->channels]; break; }
    }
    sys_os__lock__give(&amd_rocm_base__zzprivate_steps_lock);
    (void)hipStreamDestroy((hipStream_t)channel);
}

static inline bool sys_amd_rocm_base__side_channel__read(void* to, const void* from, size_t bytes, void* channel) {
    return hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToHost, (hipStream_t)channel) == hipSuccess
        && hipStreamSynchronize((hipStream_t)channel) == hipSuccess;
}

static inline bool sys_amd_rocm_base__side_channel__write(void* to, const void* from, size_t bytes, void* channel) {
    amd_rocm_base__zzpackage_blocked_drop((uint64_t)(uintptr_t)to, (uint64_t)bytes);
    return hipMemcpyAsync(to, from, bytes, hipMemcpyHostToDevice, (hipStream_t)channel) == hipSuccess
        && hipStreamSynchronize((hipStream_t)channel) == hipSuccess;
}

static inline void sys_amd_rocm_base__host_ram__free(void* at) { if (at) (void)hipHostFree(at); }

/* RAM the program already holds, made writable by the bound card: pinned and mapped where it lies. */
static inline bool sys_amd_rocm_base__host_ram__register(void* at, size_t bytes, void** card_at) {
    if (hipHostRegister(at, bytes, hipHostRegisterMapped) != hipSuccess) return false;
    if (hipHostGetDevicePointer(card_at, at, 0) == hipSuccess) return true;
    (void)hipHostUnregister(at);
    return false;
}
static inline void sys_amd_rocm_base__host_ram__unregister(void* at) { if (at) (void)hipHostUnregister(at); }

static inline bool sys_amd_rocm_base__host_ram__allocate_mapped(void** at, void** card_at, size_t bytes) {
    if (hipHostMalloc(at, bytes, hipHostMallocMapped) != hipSuccess) return false;
    if (hipHostGetDevicePointer(card_at, *at, 0) == hipSuccess) return true;
    (void)hipHostFree(*at); *at = 0;
    return false;
}

/* ── ⭐⭐ WHICH DEVICES — ONLY THE CARDS THIS FAMILY INCLUDES ──────────────────────────────────────────
 * ⚖ *"every worker process detects and takes over its own gpu"* · *"a family's device_count and
 * bind_device count only the cards it includes"*. HIP numbers every AMD card the driver shows it; this family numbers only the ones it
 * includes, in that order, so device `i` here is the i-th card this family takes. A card of another
 * family in the same box is not a device of this one at all, and cannot be bound through it.
 * ⛳ A machine with no device of this family — or no driver at all — answers zero rather than failing,
 * because a family loaded where it has nothing to drive is an ordinary machine, and zero is how its
 * workers learn there is nothing to take over. */

/* Whether the card the vendor's runtime numbers `ordinal` is this family's, asked by `gcnArchName`, `gfx906:sramecc+:xnack-`. */
static inline bool amd_rocm_base__zzprivate_takes(int ordinal) {
    hipDeviceProp_t p;
    return hipGetDeviceProperties(&p, ordinal) == hipSuccess && AMD_ROCM_BASE__TAKES(p.gcnArchName);
}

/* How many cards the vendor's runtime shows, whichever family they are. */
static inline int amd_rocm_base__zzprivate_shown(void) {
    int n = 0;
    return (hipGetDeviceCount(&n) == hipSuccess && n > 0) ? n : 0;
}

static inline uint32_t sys_amd_rocm_base__device__count(void) {
    uint32_t mine = 0u;
    for (int ordinal = 0; ordinal < amd_rocm_base__zzprivate_shown(); ++ordinal)
        if (amd_rocm_base__zzprivate_takes(ordinal)) ++mine;
    return mine;
}

/* ⛳ PER THREAD, as the vendor's runtime makes it: the device a thread binds is the one ITS allocations,
 * copies and launches go to, so each worker binds its own and none can move another's. */
static inline uint32_t sys_amd_rocm_base__device__bind(uint32_t index) {
    uint32_t mine = 0u;
    for (int ordinal = 0; ordinal < amd_rocm_base__zzprivate_shown(); ++ordinal) {
        if (!amd_rocm_base__zzprivate_takes(ordinal)) continue;
        if (mine++ == index) return (hipSetDevice(ordinal) == hipSuccess) ? 1u : 0u;
    }
    return 0u;
}

/* The device of this family the calling thread is on, or `0xFFFFFFFF` when the vendor's runtime cannot
 * say or the thread is on a card this family does not take. */
static inline uint32_t sys_amd_rocm_base__device__bound(void) {
    int d = -1;
    if (!(hipGetDevice(&d) == hipSuccess) || d < 0 || !amd_rocm_base__zzprivate_takes(d)) return 0xFFFFFFFFu;
    uint32_t mine = 0u;
    for (int ordinal = 0; ordinal < d; ++ordinal)
        if (amd_rocm_base__zzprivate_takes(ordinal)) ++mine;
    return mine;
}

/* The vendor's number for this family's device `index`, or -1. */
static inline int amd_rocm_base__zzprivate_ordinal(uint32_t index) {
    uint32_t mine = 0u;
    for (int ordinal = 0; ordinal < amd_rocm_base__zzprivate_shown(); ++ordinal) {
        if (!amd_rocm_base__zzprivate_takes(ordinal)) continue;
        if (mine++ == index) return ordinal;
    }
    return -1;
}

/* ── ⭐ ANOTHER CARD'S MEMORY, DIRECTLY ─────────────────────────────────────────────────────────────────
 * `MEASURED` 2026-10-16 on gtasanandrea (four MI50s, PCIe 4, one root complex): every pair answers yes, and a kernel
 * on one card adding 10 KB of another's takes 3.7 us a launch against 39 us for `hipMemcpyPeer` of the same bytes.
 * node03's two MI50s answer no. Turning access on twice is not an error, so it is accepted. */
static inline bool sys_amd_rocm_base__device__peer_access(uint32_t other) {
    int here = -1;
    const int there = amd_rocm_base__zzprivate_ordinal(other);
    if (hipGetDevice(&here) != hipSuccess || here < 0 || there < 0) return false;
    if (here == there) return true;
    int can = 0;
    if (hipDeviceCanAccessPeer(&can, here, there) != hipSuccess || can == 0) return false;
    const hipError_t on = hipDeviceEnablePeerAccess(there, 0);
    if (on == hipErrorPeerAccessAlreadyEnabled) { (void)hipGetLastError(); return true; }
    return on == hipSuccess;
}

/* ── MARKS: an event on stream 0, where nn launches everything. No timing: a mark is only waited for.
 * `MEASURED` 2026-10-16 on gtasanandrea: `hipStreamWaitEvent` on another card's event costs ~25 us of the calling thread's
 * time; a mark made of `hipStreamWriteValue64` / `hipStreamWaitValue64` on pinned RAM costs ~2 us, yet the 27B's token over
 * two cards took the same 23.8-23.9 ms either way — the cards' time, not the threads', is what a token waits for. */
static inline bool sys_amd_rocm_base__mark__open(void** mark) {
    return hipEventCreateWithFlags((hipEvent_t*)mark, hipEventDisableTiming) == hipSuccess;
}
static inline void sys_amd_rocm_base__mark__close(void* mark) { if (mark) (void)hipEventDestroy((hipEvent_t)mark); }
static inline bool sys_amd_rocm_base__mark__record(void* mark) { return hipEventRecord((hipEvent_t)mark, 0) == hipSuccess; }
static inline bool sys_amd_rocm_base__mark__wait(void* mark) { return hipStreamWaitEvent(0, (hipEvent_t)mark, 0) == hipSuccess; }
static inline bool sys_amd_rocm_base__side_channel__write_queued(void* to, const void* from, size_t bytes, void* channel) {
    amd_rocm_base__zzpackage_blocked_drop((uint64_t)(uintptr_t)to, (uint64_t)bytes);
    amd_rocm_base__zzpackage_queued = 1u;
    return hipMemcpyAsync(to, from, bytes, hipMemcpyHostToDevice, (hipStream_t)channel) == hipSuccess;
}
static inline bool sys_amd_rocm_base__side_channel__read_queued(void* to, const void* from, size_t bytes, void* channel) {
    amd_rocm_base__zzpackage_queued = 1u;
    return hipMemcpyAsync(to, from, bytes, hipMemcpyDeviceToHost, (hipStream_t)channel) == hipSuccess;
}
static inline bool sys_amd_rocm_base__side_channel__mark_record(void* mark, void* channel) {
    return hipEventRecord((hipEvent_t)mark, (hipStream_t)channel) == hipSuccess;
}
static inline bool sys_amd_rocm_base__mark__reached(void* mark) { return hipEventSynchronize((hipEvent_t)mark) == hipSuccess; }

/* ⛳ THE FUNCTIONS ABOVE ARE THIS FAMILY'S OWN, `sys_<family>__<object>__<method>`; `sys`'s door list names them
 * (`contracts/abi/gpu.cuh`), and the calls `sys__<object>__<method>` in `cpu/silicon/silicon_family.cuh` reach
 * them through the door table when a caller names this family. So the host side of the engine names
 * no family at all — not by discipline, but because the only thing it can reach is a pointer. */

/* ── A FILE, INTO THIS FAMILY'S MEMORY — ⚖ *"sys door"*. ▶ `sys/cpu/silicon/file.cuh`. A card: through a bounce buffer and this family's own copy. */
static inline bool sys_amd_rocm_base__file__open(const char* path, uint64_t* handle) { return sys_base__file__open(path, handle); }
static inline void sys_amd_rocm_base__file__close(uint64_t handle) { sys_base__file__close(handle); }
static inline bool sys_amd_rocm_base__file__read(uint64_t handle, uint64_t offset, uint64_t bytes, void* to) {
    return sys_base__file__read_through(handle, offset, bytes, to, sys_amd_rocm_base__memory__write);
}

/* ── A REGION OF THE CARD'S MEMORY (v4 part 3, R2; ▶ sys's `contracts/abi/gpu.cuh`) ────────────────────────────────────
 * What the bound card has free and in all, the largest one allocation — `hipMalloc` takes the whole card at once, so a
 * region is one piece — and the alignment its allocations start on (`textureAlignment`, 256 at least). The free wait:
 * `hipDeviceSynchronize`, every stream of the card — nn's launches on stream 0 and the side channels' copies. */
static inline bool sys_amd_rocm_base__memory__card_room(uint64_t* free_bytes, uint64_t* total_bytes, uint64_t* piece_most,
                                                        uint64_t* alignment) {
    size_t free_now = 0u, total = 0u;
    int d = -1;
    hipDeviceProp_t p;
    if (hipMemGetInfo(&free_now, &total) != hipSuccess || hipGetDevice(&d) != hipSuccess
        || hipGetDeviceProperties(&p, d) != hipSuccess) return false;
    *free_bytes = (uint64_t)free_now;
    *total_bytes = (uint64_t)total;
    *piece_most = (uint64_t)total;
    *alignment = p.textureAlignment > 256u ? (uint64_t)p.textureAlignment : 256u;
    return true;
}
static inline bool sys_amd_rocm_base__device__idle(void) { return hipDeviceSynchronize() == hipSuccess; }

/* The oldest step not known reached, waited for (`wait`) or asked (no wait): true once it is reached. Under the lock. */
static inline bool amd_rocm_base__zzprivate_step_reached(amd_rocm_base__card_steps* s, bool wait) {
    const unsigned k = (unsigned)((s->reached + 1u) % AMD_ROCM_BASE__ZZPRIVATE_STEPS);
    for (unsigned j = 0u; j < s->events[k]; ++j) {
        const hipError_t e = wait ? hipEventSynchronize(s->event[k][j]) : hipEventQuery(s->event[k][j]);
        if (e == hipErrorNotReady) return false;
    }
    s->reached += 1u;
    return true;
}
static inline bool sys_amd_rocm_base__step__mark(uint64_t* step) {
    amd_rocm_base__card_steps* s = amd_rocm_base__zzprivate_steps_here();
    if (s == 0) return false;
    sys_os__lock__take(&amd_rocm_base__zzprivate_steps_lock);
    bool marked = !s->untracked;
    if (marked && s->marked - s->reached >= AMD_ROCM_BASE__ZZPRIVATE_STEPS - 1u)
        (void)amd_rocm_base__zzprivate_step_reached(s, true);                  /* the ring full: its oldest waited for */
    const unsigned k = (unsigned)((s->marked + 1u) % AMD_ROCM_BASE__ZZPRIVATE_STEPS);
    unsigned n = 0u;
    for (unsigned q = 0u; marked && q <= s->channels; ++q, ++n) {
        if (s->event[k][n] == 0 && hipEventCreateWithFlags(&s->event[k][n], hipEventDisableTiming) != hipSuccess) {
            s->event[k][n] = 0;
            marked = false;
        }
        if (marked) marked = hipEventRecord(s->event[k][n], q == 0u ? (hipStream_t)0 : s->channel[q - 1u]) == hipSuccess;
    }
    if (marked) {
        s->events[k] = n;
        s->marked += 1u;
        *step = s->marked;
    }
    sys_os__lock__give(&amd_rocm_base__zzprivate_steps_lock);
    return marked;
}
static inline bool sys_amd_rocm_base__step__completed(uint64_t* step) {
    amd_rocm_base__card_steps* s = amd_rocm_base__zzprivate_steps_here();
    if (s == 0) return false;
    sys_os__lock__take(&amd_rocm_base__zzprivate_steps_lock);
    while (s->reached < s->marked && amd_rocm_base__zzprivate_step_reached(s, false)) {}
    *step = s->reached;
    sys_os__lock__give(&amd_rocm_base__zzprivate_steps_lock);
    return true;
}
static inline bool sys_amd_rocm_base__step__wait(uint64_t step) {
    amd_rocm_base__card_steps* s = amd_rocm_base__zzprivate_steps_here();
    if (s == 0) return false;
    sys_os__lock__take(&amd_rocm_base__zzprivate_steps_lock);
    while (s->reached < step && s->reached < s->marked) (void)amd_rocm_base__zzprivate_step_reached(s, true);
    sys_os__lock__give(&amd_rocm_base__zzprivate_steps_lock);
    return true;
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_SYS_CUH */
