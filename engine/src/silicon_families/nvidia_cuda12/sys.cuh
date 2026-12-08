#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_SYS_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_SYS_CUH
/* ══ sys's DOORS — nvidia_cuda12 ══════════════════════════════════════════════════════════════════════
 * What `sys` asks of every family (`sys/contracts/abi/gpu.cuh`), answered for this one. Each of them
 * is a plain host function: no `__device__`, no launch, nothing that runs on the card. What runs on
 * the card is `nn.cuh`, beside it. */
/* ⛳ THE FAMILY'S OWN RUNTIME, NAMED HERE RATHER THAN INHERITED from whatever included this. */
#include "../../packages/sys/cpu/silicon/file.cuh"   /* opening and reading a file, written once for every family */
#include <cuda_runtime.h>
/* the out-of-line mark the sources write (▶ `environment.cuh`, the host's): here the device compiler's own */
#define SYS__NOINLINE __noinline__
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "includes.cuh"   /* which cards are this family's */


/* ⭐ NO MORE THAN THE CARD HAS FREE. Windows' driver — and WSL2's, through it — lets `cudaMalloc` succeed past the card's
 *   own memory by default (its "sysmem fallback"), the rest in the PC's RAM, read over PCIe at every use: a boot that does
 *   not fit then boots, and a setup that tries boots until one fits puts on the card what belongs on the CPU (SHIP-10: the
 *   35B D8E4's experts on a 16 GB card under WSL2, ~6 tokens/s). So an allocation past what `cudaMemGetInfo` says is free
 *   is refused here, as the card itself refuses it on Linux. A boot's allocations are megabytes and more; the few bytes a
 *   top k lands in, a call at a time where the heap is not registered with the card, are not asked about. */
static inline bool sys_nvidia_cuda12__memory__allocate(void** at, size_t bytes) {
    size_t free_bytes = 0, total_bytes = 0;
    if (bytes >= ((size_t)1 << 20) && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && bytes > free_bytes) return false;
    return cudaMalloc(at, bytes) == cudaSuccess;
}
static inline void sys_nvidia_cuda12__memory__free(void* at)           { if (at) (void)cudaFree(at); }
static inline bool sys_nvidia_cuda12__memory__zero(void* at, size_t bytes) { return cudaMemset(at, 0, bytes) == cudaSuccess; }

static inline bool sys_nvidia_cuda12__memory__read(void* to, const void* from, size_t bytes) {
    return cudaMemcpy(to, from, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

static inline bool sys_nvidia_cuda12__memory__write(void* to, const void* from, size_t bytes) {
    return cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
}

/* the caller's work on stream 0, not the device's — ▶ amd_rocm6_wave64's own (`REASONED` the same here; not measured) */
/* ⭐ A LAUNCH THE RUNTIME REFUSED IS REMEMBERED UNTIL ITS DEVICE IS WAITED FOR (⚖ 2026-11-19, the code review's row 4).
 *   The wait after a refused launch reports nothing, and the door's output keeps the bytes it had: a program would go on
 *   over a buffer no kernel wrote. So the launch raises its device's flag, and the next `sys__device__completed` on that device
 *   answers false once, having waited: the engine raises that as a fault (`SYS__VERB_ABI__FAULT_WORK`), the program's
 *   turn ends in an error, and the machine stays up. A device's flag and not a thread's: the thread that collects a
 *   program's answer waits for each worker's device, and is not always the thread that launched there. */
#define NVIDIA_CUDA12__ZZPRIVATE_DEVICES_SEEN 64
static volatile unsigned int nvidia_cuda12__zzprivate_refused[NVIDIA_CUDA12__ZZPRIVATE_DEVICES_SEEN];
static inline void nvidia_cuda12__zzpackage_launch_refused(void) {
    int d = -1;
    if (cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < NVIDIA_CUDA12__ZZPRIVATE_DEVICES_SEEN) nvidia_cuda12__zzprivate_refused[d] = 1u;
}
static inline bool sys_nvidia_cuda12__device__completed(void) {
    const bool waited = cudaStreamSynchronize(0) == cudaSuccess;
    int d = -1;
    if (cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < NVIDIA_CUDA12__ZZPRIVATE_DEVICES_SEEN && nvidia_cuda12__zzprivate_refused[d] != 0u) {
        nvidia_cuda12__zzprivate_refused[d] = 0u;
        return false;
    }
    return waited;
}

static inline bool sys_nvidia_cuda12__side_channel__open(void** channel) {
    return cudaStreamCreateWithFlags((cudaStream_t*)channel, cudaStreamNonBlocking) == cudaSuccess;
}

static inline void sys_nvidia_cuda12__side_channel__close(void* channel) {
    if (channel) (void)cudaStreamDestroy((cudaStream_t)channel);
}

static inline bool sys_nvidia_cuda12__side_channel__read(void* to, const void* from, size_t bytes, void* channel) {
    return cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)channel) == cudaSuccess
        && cudaStreamSynchronize((cudaStream_t)channel) == cudaSuccess;
}

static inline bool sys_nvidia_cuda12__side_channel__write(void* to, const void* from, size_t bytes, void* channel) {
    return cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, (cudaStream_t)channel) == cudaSuccess
        && cudaStreamSynchronize((cudaStream_t)channel) == cudaSuccess;
}

static inline void sys_nvidia_cuda12__host_ram__free(void* at) { if (at) (void)cudaFreeHost(at); }

/* RAM the program already holds, made writable by the bound card: pinned and mapped where it lies. */
static inline bool sys_nvidia_cuda12__host_ram__register(void* at, size_t bytes, void** card_at) {
    if (cudaHostRegister(at, bytes, cudaHostRegisterMapped) != cudaSuccess) return false;
    if (cudaHostGetDevicePointer(card_at, at, 0) == cudaSuccess) return true;
    (void)cudaHostUnregister(at);
    return false;
}
static inline void sys_nvidia_cuda12__host_ram__unregister(void* at) { if (at) (void)cudaHostUnregister(at); }

static inline bool sys_nvidia_cuda12__host_ram__allocate_mapped(void** at, void** card_at, size_t bytes) {
    if (cudaHostAlloc(at, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    if (cudaHostGetDevicePointer(card_at, *at, 0) == cudaSuccess) return true;
    (void)cudaFreeHost(*at); *at = 0;
    return false;
}

/* ── ⭐⭐ WHICH DEVICES — ONLY THE CARDS THIS FAMILY INCLUDES ──────────────────────────────────────────
 * ⚖ *"every worker process detects and takes over its own gpu"* · *"a family's device_count and
 * bind_device count only the cards it includes"*. CUDA numbers every NVIDIA card the driver shows it; this family numbers only the ones it
 * includes, in that order, so device `i` here is the i-th card this family takes. A card of another
 * family in the same box is not a device of this one at all, and cannot be bound through it.
 * ⛳ A machine with no device of this family — or no driver at all — answers zero rather than failing,
 * because a family loaded where it has nothing to drive is an ordinary machine, and zero is how its
 * workers learn there is nothing to take over. */

/* Whether the card the vendor's runtime numbers `ordinal` is this family's, asked by its compute capability, as `sm_86`
 * — and by its name, as the program names it, so a Turing card without tensor cores is not (▶ `includes.cuh`). */
/* ⛳ ASKED ONCE A CARD: `cudaGetDeviceProperties` is a driver query of every property, `MEASURED` 1.56 ms a call on the
 *   precision's 5060 Ti (nsys), and the binding and the count ask this at every token's boundary — three calls, 4.7 ms
 *   of Inkling 2 Mini's 23.5 ms token, the card idle through them. A card's model does not change in a process, so the
 *   answer is kept: 0 not yet asked, 1 this family's, 2 not. Two threads asking at once each write the same answer. */
/* Whether this binary carries code for a card of compute capability `major.minor`: nvcc's `__CUDA_ARCH_LIST__` (11.5 on)
 *   names what it was built for. An nvcc that builds no Volta leaves `sm_70` out of a family whose row names it
 *   (`scripts/build_silicon_families.sh`, `release/scripts/build.py`), and such a card is not this family's. */
static inline bool nvidia_cuda12__zzprivate_built_for(int major, int minor) {
#if defined(__CUDA_ARCH_LIST__)
    static const int built[] = { __CUDA_ARCH_LIST__ };
    for (size_t i = 0u; i < sizeof built / sizeof built[0]; ++i)
        if (built[i] == major * 100 + minor * 10) return true;
    return false;
#else
    (void)major; (void)minor;
    return true;
#endif
}

static inline bool nvidia_cuda12__zzprivate_takes(int ordinal) {
    static volatile uint8_t known[64];
    if (ordinal >= 0 && ordinal < 64 && known[ordinal] != 0u) return known[ordinal] == 1u;
    cudaDeviceProp p;
    char card[24];
    if (cudaGetDeviceProperties(&p, ordinal) != cudaSuccess) return false;
    snprintf(card, sizeof card, silicon_families__no_tensor_cores(p.major, p.minor, p.name) ? "sm_%d%d:tc-" : "sm_%d%d",
             p.major, p.minor);
    const bool mine = nvidia_cuda12__includes(card) && nvidia_cuda12__zzprivate_built_for(p.major, p.minor);
    if (ordinal >= 0 && ordinal < 64) known[ordinal] = mine ? 1u : 2u;
    return mine;
}

/* How many cards the vendor's runtime shows, whichever family they are. */
static inline int nvidia_cuda12__zzprivate_shown(void) {
    int n = 0;
    return (cudaGetDeviceCount(&n) == cudaSuccess && n > 0) ? n : 0;
}

static inline uint32_t sys_nvidia_cuda12__device__count(void) {
    uint32_t mine = 0u;
    for (int ordinal = 0; ordinal < nvidia_cuda12__zzprivate_shown(); ++ordinal)
        if (nvidia_cuda12__zzprivate_takes(ordinal)) ++mine;
    return mine;
}

/* ⛳ PER THREAD, as the vendor's runtime makes it: the device a thread binds is the one ITS allocations,
 * copies and launches go to, so each worker binds its own and none can move another's. */
static inline uint32_t sys_nvidia_cuda12__device__bind(uint32_t index) {
    uint32_t mine = 0u;
    for (int ordinal = 0; ordinal < nvidia_cuda12__zzprivate_shown(); ++ordinal) {
        if (!nvidia_cuda12__zzprivate_takes(ordinal)) continue;
        if (mine++ == index) return (cudaSetDevice(ordinal) == cudaSuccess) ? 1u : 0u;
    }
    return 0u;
}

/* The device of this family the calling thread is on, or `0xFFFFFFFF` when the vendor's runtime cannot
 * say or the thread is on a card this family does not take. */
static inline uint32_t sys_nvidia_cuda12__device__bound(void) {
    int d = -1;
    if (!(cudaGetDevice(&d) == cudaSuccess) || d < 0 || !nvidia_cuda12__zzprivate_takes(d)) return 0xFFFFFFFFu;
    uint32_t mine = 0u;
    for (int ordinal = 0; ordinal < d; ++ordinal)
        if (nvidia_cuda12__zzprivate_takes(ordinal)) ++mine;
    return mine;
}

/* The vendor's number for this family's device `index`, or -1. */
static inline int nvidia_cuda12__zzprivate_ordinal(uint32_t index) {
    uint32_t mine = 0u;
    for (int ordinal = 0; ordinal < nvidia_cuda12__zzprivate_shown(); ++ordinal) {
        if (!nvidia_cuda12__zzprivate_takes(ordinal)) continue;
        if (mine++ == index) return ordinal;
    }
    return -1;
}

/* ── ANOTHER CARD'S MEMORY, DIRECTLY — the ROCm family's door under CUDA's names. ⚠ ASSUMED: written without a CUDA
 * compiler or two NVIDIA cards to run it on; a consumer card commonly answers no, and the caller then refuses. */
static inline bool sys_nvidia_cuda12__device__peer_access(uint32_t other) {
    int here = -1;
    const int there = nvidia_cuda12__zzprivate_ordinal(other);
    if (cudaGetDevice(&here) != cudaSuccess || here < 0 || there < 0) return false;
    if (here == there) return true;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, here, there) != cudaSuccess || can == 0) return false;
    const cudaError_t on = cudaDeviceEnablePeerAccess(there, 0);
    if (on == cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); return true; }
    return on == cudaSuccess;
}

/* ── MARKS: an event on stream 0, where nn launches everything. */
static inline bool sys_nvidia_cuda12__mark__open(void** mark) {
    return cudaEventCreateWithFlags((cudaEvent_t*)mark, cudaEventDisableTiming) == cudaSuccess;
}
static inline void sys_nvidia_cuda12__mark__close(void* mark) { if (mark) (void)cudaEventDestroy((cudaEvent_t)mark); }
static inline bool sys_nvidia_cuda12__mark__record(void* mark) { return cudaEventRecord((cudaEvent_t)mark, 0) == cudaSuccess; }
static inline bool sys_nvidia_cuda12__mark__wait(void* mark) { return cudaStreamWaitEvent(0, (cudaEvent_t)mark, 0) == cudaSuccess; }
static inline bool sys_nvidia_cuda12__side_channel__write_queued(void* to, const void* from, size_t bytes, void* channel) {
    return cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, (cudaStream_t)channel) == cudaSuccess;
}
static inline bool sys_nvidia_cuda12__side_channel__read_queued(void* to, const void* from, size_t bytes, void* channel) {
    return cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)channel) == cudaSuccess;
}
static inline bool sys_nvidia_cuda12__side_channel__mark_record(void* mark, void* channel) {
    return cudaEventRecord((cudaEvent_t)mark, (cudaStream_t)channel) == cudaSuccess;
}
static inline bool sys_nvidia_cuda12__mark__reached(void* mark) { return cudaEventSynchronize((cudaEvent_t)mark) == cudaSuccess; }

/* ⛳ THE FUNCTIONS ABOVE ARE THIS FAMILY'S OWN, `sys_<family>__<object>__<method>`; `sys`'s door list names them
 * (`contracts/abi/gpu.cuh`), and the calls `sys__<object>__<method>` in `cpu/silicon/silicon_family.cuh` reach
 * them through the door table when a caller names this family. So the host side of the engine names
 * no family at all — not by discipline, but because the only thing it can reach is a pointer. */

/* ── A FILE, INTO THIS FAMILY'S MEMORY — ⚖ *"sys door"*. ▶ `sys/cpu/silicon/file.cuh`. A card: through a bounce buffer and this family's own copy. */
static inline bool sys_nvidia_cuda12__file__open(const char* path, uint64_t* handle) { return sys_base__file__open(path, handle); }
static inline void sys_nvidia_cuda12__file__close(uint64_t handle) { sys_base__file__close(handle); }
static inline bool sys_nvidia_cuda12__file__read(uint64_t handle, uint64_t offset, uint64_t bytes, void* to) {
    return sys_base__file__read_through(handle, offset, bytes, to, sys_nvidia_cuda12__memory__write);
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_SYS_CUH */
