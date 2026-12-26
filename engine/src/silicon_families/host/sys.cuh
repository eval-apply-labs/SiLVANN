#ifndef SILVANN__SILICON_FAMILIES_HOST_SYS_CUH
#define SILVANN__SILICON_FAMILIES_HOST_SYS_CUH
/* ══ ⭐⭐ THE HOST SEAM — CPU. THE CARD THAT IS NOT A CARD ═══════════════════════════════════════════
 *
 * ⚖ *"sys and the evaluator go host"*, and ⚖ *"include all architectures for the cpu
 * end and load to the gpu their specific version … decide at runtime which silicon we are operating on."*
 *
 * The CONTRACT is in `silicon__header.cuh`; the shape is `hip/host.cuh`'s, verb for verb. What is
 * different here is the thing the contract was written around and never had to say out loud:
 *
 * ⛔⛔ **THERE IS NO SECOND ADDRESS SPACE, SO EVERY TRANSFER IS A COPY AND EVERY SYNC IS NOTHING.**
 * `sys__memory__allocate` is `malloc`, `sys__memory__read` and `sys__memory__write` are `memcpy` in the two directions, and
 * `sys__device__completed` returns
 * true having done nothing at all. ⇒ ★ THE SEAM'S TWELVE VERBS ARE NOT "WHAT A GPU DOES" — they are
 * WHAT A CALLER NEEDS SAID, and on a CPU most of them are already true. That the contract degenerates
 * this gracefully is evidence it was drawn in the right place.
 *
 * ⛔ **AND `sys__device__completed` RETURNING TRUE IS A CLAIM, NOT A STUB.** Its contract is *"every operation I asked
 * for has finished"*, and on a CPU that is satisfied the moment the call that asked returns — a `memcpy`
 * has already happened, a `malloc` has already happened. A caller that treats a `true` from here as
 * weaker than a `true` from HIP would be wrong; it is STRONGER, because there was never a queue.
 * ⚠ **WHAT WOULD FALSIFY THAT: the moment this build starts launching real kernels through the doors in
 * `nn/gpu/doors.cuh`.** Those ARE queued, and then `sys__device__completed` owes a `hipDeviceSynchronize` on
 * whichever card the compute went to — which is a DIFFERENT card object from this one. ▶ the open
 * question below.
 *
 * ⛳ THE HOST-RAM PAIR IS ALSO A PLAIN ALLOCATION. "Pinned" means *"a DMA engine may read this without
 * the OS moving it"*, and with no DMA engine in the picture there is nothing to pin against. The pair
 * is kept rather than refused because a caller asking to pin is asking for memory it may hand to a
 * transfer, and it gets exactly that.
 *
 * ── ⚖ TWO SILICONS IN ONE PROGRAM, AND THE CALLER SAYS WHICH ────────────────────────────────────────
 * The engine has two at once: this one, for the lisp heap and the evaluator's own memory, and
 * a real card for the compute the doors launch. ⚖ *"a wrapper that has the arch as an argument"* — every
 * host operation names its family, so an allocation for the language names this one and an allocation for
 * the compute names the card's, and neither can land on the other. ▶ `cpu/silicon/silicon_family.cuh`.
 */
#include "../../packages/sys/cpu/silicon/file.cuh"   /* opening and reading a file, written once for every family */
#include <stdlib.h>
#include <string.h>
#include "../../packages/sys/cpu/silicon/silicon_family.cuh"   /* the table it offers itself into, and sys's doors */
#include "../roster.cuh"                                       /* its number */

static inline bool sys_host__memory__allocate(void** at, size_t bytes) {
    if (at == 0) return false;
    *at = malloc(bytes);
    return *at != 0;
}
static inline void sys_host__memory__free(void* at) { if (at) free(at); }

static inline bool sys_host__memory__zero(void* at, size_t bytes) {
    if (at == 0) return false;
    memset(at, 0, bytes);
    return true;
}

/* ⛳ BOTH DIRECTIONS ARE THE SAME CALL, and naming them separately is not redundancy — it is the
 * contract's vocabulary, and a caller reading `sys__memory__read` at a use site learns which way the data went
 * without looking anything up. `memmove` rather than `memcpy` because with one address space a caller
 * CAN hand us overlapping regions, which on a real card is impossible by construction. */
static inline bool sys_host__memory__read(void* to, const void* from, size_t bytes) {
    if (to == 0 || from == 0) return false;
    memmove(to, from, bytes);
    return true;
}
static inline bool sys_host__memory__write(void* to, const void* from, size_t bytes) {
    if (to == 0 || from == 0) return false;
    memmove(to, from, bytes);
    return true;
}

static inline bool sys_host__device__completed(void) { return true; }

/* ⛳ A SIDE CHANNEL WITH NOTHING TO BE BESIDE. A stream exists so a transfer can be ordered against
 * other work without blocking the caller; here the transfer has already happened by the time the call
 * returns, so an ordering primitive has nothing left to order. The handle is a non-null token rather
 * than a real object so that a caller checking `channel != 0` — which the contract lets it do —
 * still sees an open channel. */
static inline bool sys_host__side_channel__open(void** channel) {
    if (channel == 0) return false;
    *channel = (void*)&sys_host__device__completed;   /* a stable, non-null, never-dereferenced token */
    return true;
}
static inline void sys_host__side_channel__close(void* channel) { (void)channel; }

/* ⛳ THE SIDE CHANNEL IS WHERE THE HOST TALKS TO RUNNERS THAT ARE STILL GOING — the stop word, and a
 * base's fill followed by its status — so its writes are FENCED and its reads are fenced after. A caller
 * relies on send order: the fill is sent before the status that says it is there, and a runner that sees
 * the status must see the fill. A release fence before each write keeps everything written earlier ahead
 * of it; an acquire fence after each read keeps what the caller reads next behind it. `REASONED`: on
 * x86 both are compiler barriers only and nothing here changes; on a weakly ordered CPU they are what
 * makes the order the callers assume true. ⚠ The copies themselves are still plain, not atomic stores. */
static inline bool sys_host__side_channel__read(void* to, const void* from, size_t bytes, void* channel) {
    (void)channel;
    const bool ok = sys_host__memory__read(to, from, bytes);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return ok;
}
static inline bool sys_host__side_channel__write(void* to, const void* from, size_t bytes, void* channel) {
    (void)channel;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    return sys_host__memory__write(to, from, bytes);
}

static inline void sys_host__host_ram__free(void* at) { sys_host__memory__free(at); }
/* On a CPU the program and the "card" are one address space, so both views are the same bytes. */
/* On a CPU the memory is already the "card's", at the same address. */
static inline bool sys_host__host_ram__register(void* at, size_t bytes, void** card_at) {
    (void)bytes; *card_at = at;
    return at != 0;
}
static inline void sys_host__host_ram__unregister(void* at) { (void)at; }
static inline bool sys_host__host_ram__allocate_mapped(void** at, void** card_at, size_t bytes) {
    if (!sys_host__memory__allocate(at, bytes)) return false;
    *card_at = *at;
    return true;
}

/* ── A FILE, INTO THIS FAMILY'S MEMORY — ⚖ *"sys door"*. ▶ `sys/cpu/silicon/file.cuh`. The memory is the program's, so the bytes go straight in. */
static inline bool sys_host__file__open(const char* path, uint64_t* handle) { return sys_base__file__open(path, handle); }
static inline void sys_host__file__close(uint64_t handle) { sys_base__file__close(handle); }
static inline bool sys_host__file__read(uint64_t handle, uint64_t offset, uint64_t bytes, void* to) {
    return sys_base__file__read(handle, offset, bytes, to);
}

/* ── THE HOST AS A FAMILY ────────────────────────────────────────────────────────────────────────────
 * ⛳ Same shape as `hip`'s and `cuda`'s, compiled into the program rather than loaded: one device, the
 * process itself, which every thread is already on — and only `sys`'s doors, because nothing is launched here. */
static inline uint32_t sys_host__device__count(void) { return 1u; }
static inline uint32_t sys_host__device__bind(uint32_t index) { return index == 0u ? 1u : 0u; }
static inline uint32_t sys_host__device__bound(void) { return 0u; }

/* ── DIRECT ACCESS AND MARKS — the one device is the process, and its work is done when the call
 * that asked returns, so there is nothing to wait for. */
static inline bool sys_host__device__peer_access(uint32_t other) { return other < sys_host__device__count(); }
static inline bool sys_host__mark__open(void** mark) {
    if (mark == 0) return false;
    *mark = (void*)&sys_host__device__completed;   /* a stable, non-null, never-dereferenced token */
    return true;
}
static inline void sys_host__mark__close(void* mark) { (void)mark; }
static inline bool sys_host__mark__record(void* mark) { return mark != 0; }
static inline bool sys_host__mark__wait(void* mark) { return mark != 0; }
/* A queued copy is done when the call returns, so a mark is reached as soon as it is recorded. */
static inline bool sys_host__side_channel__write_queued(void* to, const void* from, size_t bytes, void* channel) {
    return sys_host__side_channel__write(to, from, bytes, channel);
}
static inline bool sys_host__side_channel__read_queued(void* to, const void* from, size_t bytes, void* channel) {
    return sys_host__side_channel__read(to, from, bytes, channel);
}
static inline bool sys_host__side_channel__mark_record(void* mark, void* channel) { (void)channel; return mark != 0; }
static inline bool sys_host__mark__reached(void* mark) { return mark != 0; }

/* ── A CARD'S MEMORY AS REGIONS (v4 part 3, R2): none here — this family computes on the processors, whose memory is the
 * host's regions — so a card's region is refused (MECL); and its work is done when the call that asked returns. */
static inline bool sys_host__memory__card_room(uint64_t* free_bytes, uint64_t* total_bytes, uint64_t* piece_most,
                                             uint64_t* alignment) {
    (void)free_bytes; (void)total_bytes; (void)piece_most; (void)alignment;
    return false;
}
static inline bool sys_host__device__idle(void) { return true; }
/* No steps: a launch here is done when the call that asked for it returns, so nothing waits to be released. */
static inline bool sys_host__step__mark(uint64_t* step) { (void)step; return false; }
static inline bool sys_host__step__completed(uint64_t* step) { (void)step; return false; }
static inline bool sys_host__step__wait(uint64_t step) { (void)step; return true; }
/* nothing is queued: the blocks have run when the call returns (▶ sys's `sys__device__queued_word`) */
static inline uint32_t* sys_host__device__queued_word(void) { return 0; }

/* sys's doors, filled from sys's own list the way a loaded family fills them. */
#define SYS__SILICON_FAMILY__THIS host
#define HOST__ZZPRIVATE_DOOR(PKG, RET, NAME, FN, PARAMS)  FN,
static const sys__dispatcher host__sys_dispatcher = {
    (uint32_t)sizeof(sys__dispatcher), sys__CONTRACT__DOORS(HOST__ZZPRIVATE_DOOR, sys) };
#undef HOST__ZZPRIVATE_DOOR
#undef SYS__SILICON_FAMILY__THIS

/* ⛳ ONE TABLE, `sys`'s, in slot 0, which is `sys`'s by the package roster: nothing is launched on the host,
 * so no other package has doors here, and a verb that needs a card refuses on it as on any family without
 * that package's doors. */
static const void* const host__package_dispatchers[1] = { (const void*)&host__sys_dispatcher };
static const sys__silicon_family host__silicon_family = {
    SYS__SILICON_FAMILY__ABI_VERSION, (uint32_t)sizeof(sys__silicon_family), host__family_id,
    1u, "host", host__package_dispatchers,
};
static const bool host__family_offered = sys__silicon_family__offer(&host__silicon_family);

#endif /* SILVANN__SILICON_FAMILIES_HOST_SYS_CUH */
