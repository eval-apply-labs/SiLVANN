#ifndef SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL2_BASE_SYS_CUH
#define SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL2_BASE_SYS_CUH
/* ══ sys's DOORS — khronos_opencl2_base ════════════════════════════════════════════════════════════════════
 *
 * sys's doors through OpenCL 2.0. Where HIP hands out device pointers, this family uses SHARED VIRTUAL
 * MEMORY: `clSVMAlloc` answers a pointer that means the same address on the host and on the card, so
 * everything `sys` does with a card address — offsets, the heap's arithmetic, a pointer in a kernel's
 * arguments — is unchanged. A coarse-grained allocation is card memory the host must not dereference,
 * which is what `sys` already promises; mapped host RAM is a fine-grained one, which both sides may touch.
 *
 * ⛔⛔ ONE CONTEXT PER CARD, AND AN ALLOCATION BELONGS TO THE CARD IT WAS MADE ON — as HIP's does. A context
 *   over several cards makes a coarse-grained allocation reachable from all of them, and the runtime does
 *   that by putting it in HOST RAM: `MEASURED` on the MI50, 129 MB read by one kernel at
 *   ~800 GB/s from a one-card context and at 13 GB/s — PCIe — from a two-card one. The family's first
 *   shape was the second, and every weight was read across the bus.
 * ⛳ And one in-order queue per card, so work on a card runs in the order it was asked for, as a HIP
 *   stream does. A thread's bound card is its own (`__thread`), as the vendor runtimes make it.
 * ⛳ OPENCL HAS NO "CURRENT DEVICE", so the family keeps the thread's and answers device 0 until a thread
 *   binds another — which is what HIP does.
 * ⭐ EVERY LIVE ALLOCATION IS KEPT IN A LIST, WITH ITS CARD, because a kernel may be handed any address
 *   inside any of them, and a coarse-grained allocation is only guaranteed present on the card for a
 *   kernel told it may use it. A launch hands the runtime the bound card's (`nn.cuh`); a copy, a fill and
 *   a free go to the queue of the card that owns the address. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#define CL_TARGET_OPENCL_VERSION 200
#include "../../packages/sys/cpu/silicon/file.cuh"   /* opening and reading a file, written once for every family */
#include <CL/cl.h>
#include "../../operating_systems/os.cuh"   /* threads, locks and conditions: the system's */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* ⭐ ONE SOURCE, TWO FAMILIES (▶ manifest.cuh): the family built from it names its cards and itself —
 *   `KHRONOS_OPENCL2_BASE__TAKES(card)` its own `includes`, `KHRONOS_OPENCL2_BASE__NAME` its name in what it reports
 *   (▶ khronos_opencl2/unit.cuh, intel_opencl2/unit.cuh) */
#ifndef KHRONOS_OPENCL2_BASE__TAKES
#error "a family built from khronos_opencl2_base names its cards: define KHRONOS_OPENCL2_BASE__TAKES(card) before this file"
#endif
#ifndef KHRONOS_OPENCL2_BASE__NAME
#error "a family built from khronos_opencl2_base names itself: define KHRONOS_OPENCL2_BASE__NAME before this file"
#endif
/* ⭐ AN ALLOCATION PAST THE DEVICE'S LARGEST, AND THE KERNELS' OPTIONS — a family's, where its vendor's OpenCL asks for one:
 *   `KHRONOS_OPENCL2_BASE__LARGE_FLAG` added to `clSVMAlloc`'s flags for an allocation larger than
 *   `CL_DEVICE_MAX_MEM_ALLOC_SIZE` (0, none, by default: the allocation is asked for as it is), and
 *   `KHRONOS_OPENCL2_BASE__BUILD_OPTIONS` after `-cl-std=CL2.0` (▶ intel_opencl2/unit.cuh) */
#ifndef KHRONOS_OPENCL2_BASE__LARGE_FLAG
#define KHRONOS_OPENCL2_BASE__LARGE_FLAG  0
#endif
#ifndef KHRONOS_OPENCL2_BASE__BUILD_OPTIONS
#define KHRONOS_OPENCL2_BASE__BUILD_OPTIONS ""
#endif
/* ⭐ AMD'S OPENCL TOLD TO DISPATCH ON THE CALLING THREAD — a family's, where AMD's cards are among its own (▶
 *   khronos_opencl2/unit.cuh; 0, untouched, by default): ROCm's OpenCL hands every command to a thread of its own unless
 *   `AMD_DIRECT_DISPATCH` is 1, as HIP's is by default on Linux. Set at the stand-up, before this family's first OpenCL
 *   call opens the runtime, which reads its settings then; never over a value the user set. `MEASURED` on node03's MI50,
 *   ROCm 6.1.3: a wait's return 17 → 8 µs, a token of Inkling 2 Mini 42.6 → 37.3 ms, every check the same digits
 *   (measurements/2026-11-24_nn207_inkling2_rates_node03.md ㉒). Only AMD's runtime reads the name — `REASONED`: it is
 *   ROCclr's own setting, and Intel's runtime has its own (not run on an Intel card here). Where something in the process
 *   opened OpenCL first — the system's listing of Intel's GPUs beside an AMD card, another OpenCL family — AMD's runtime
 *   is already up and this does nothing: its slower dispatch, the same answers.
 * ⛳ LINUX ONLY: AMD's OpenCL on Windows has not been run with it. */
#ifndef KHRONOS_OPENCL2_BASE__DIRECT_DISPATCH
#define KHRONOS_OPENCL2_BASE__DIRECT_DISPATCH 0
#endif

#define KHRONOS_OPENCL2_BASE__DEVICES_MAX  16u

typedef struct khronos_opencl2_base__allocation {
    void*    at;
    size_t   bytes;
    uint32_t card;                                              /* whose context it was made in */
} khronos_opencl2_base__allocation;

typedef struct khronos_opencl2_base__state {
    cl_uint          count;                                     /* cards of this family, in platform order */
    cl_device_id     device[KHRONOS_OPENCL2_BASE__DEVICES_MAX];
    cl_context       context[KHRONOS_OPENCL2_BASE__DEVICES_MAX];     /* one each: ▶ the note above */
    cl_command_queue queue[KHRONOS_OPENCL2_BASE__DEVICES_MAX];       /* one in-order queue each */
    sys_os__lock    lock;                                      /* the live list, and a kernel's arguments */
    khronos_opencl2_base__allocation* live;                          /* every allocation not yet freed */
    size_t           live_count, live_room;
    uint64_t         changed[KHRONOS_OPENCL2_BASE__DEVICES_MAX];     /* a card's live list changed, counted (▶ nn.cuh's launch) */
    uint64_t         launched[KHRONOS_OPENCL2_BASE__DEVICES_MAX];    /* ...as it stood at the card's last launch */
} khronos_opencl2_base__state;

static khronos_opencl2_base__state khronos_opencl2_base__zzprivate_state = { 0u, {0}, {0}, {0}, SYS_OS__LOCK_INIT, 0, 0u, 0u, {0}, {0} };
static sys_os__once          khronos_opencl2_base__zzprivate_once  = SYS_OS__ONCE_INIT;
static __thread uint32_t      khronos_opencl2_base__zzprivate_bound = 0u;

/* Whether a device can do what this family asks of it: both kinds of shared virtual memory. */
static inline bool khronos_opencl2_base__zzprivate_svm(cl_device_id d) {
    cl_device_svm_capabilities svm = 0;
    if (clGetDeviceInfo(d, CL_DEVICE_SVM_CAPABILITIES, sizeof svm, &svm, 0) != CL_SUCCESS) return false;
    return (svm & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER) && (svm & CL_DEVICE_SVM_FINE_GRAIN_BUFFER);
}

/* Find this family's cards on the first platform that has any, and stand up a context and a queue for
 * each. Once per process; a machine with none leaves the count at zero, and a card whose context or queue
 * will not stand up takes the family's cards with it — a partial set would renumber the rest. */
static void khronos_opencl2_base__zzprivate_stand_up(void) {
    khronos_opencl2_base__state* s = &khronos_opencl2_base__zzprivate_state;
#if KHRONOS_OPENCL2_BASE__DIRECT_DISPATCH && defined(__linux__)
    (void)setenv("AMD_DIRECT_DISPATCH", "1", 0);          /* 0: a value already set stays (▶ above) */
#endif
    cl_platform_id platforms[8]; cl_uint np = 0u;
    if (clGetPlatformIDs(8u, platforms, &np) != CL_SUCCESS) return;
    for (cl_uint p = 0u; p < np && p < 8u && s->count == 0u; ++p) {
        cl_device_id all[KHRONOS_OPENCL2_BASE__DEVICES_MAX]; cl_uint nd = 0u;
        if (clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, KHRONOS_OPENCL2_BASE__DEVICES_MAX, all, &nd) != CL_SUCCESS) continue;
        for (cl_uint d = 0u; d < nd && d < KHRONOS_OPENCL2_BASE__DEVICES_MAX; ++d) {
            char name[256] = {0};
            if (clGetDeviceInfo(all[d], CL_DEVICE_NAME, sizeof name - 1u, name, 0) != CL_SUCCESS) continue;
            if (KHRONOS_OPENCL2_BASE__TAKES(name) && khronos_opencl2_base__zzprivate_svm(all[d])) s->device[s->count++] = all[d];
        }
    }
    if (s->count == 0u) return;
    cl_int err = CL_SUCCESS;
    for (cl_uint d = 0u; d < s->count; ++d) {
        s->context[d] = clCreateContext(0, 1u, &s->device[d], 0, 0, &err);
        if (err != CL_SUCCESS) { s->count = 0u; return; }
        s->queue[d] = clCreateCommandQueueWithProperties(s->context[d], s->device[d], 0, &err);
        if (err != CL_SUCCESS) { s->count = 0u; return; }
    }
}

static inline khronos_opencl2_base__state* khronos_opencl2_base__zzpackage_up(void) {
    sys_os__once__run(&khronos_opencl2_base__zzprivate_once, khronos_opencl2_base__zzprivate_stand_up);
    return khronos_opencl2_base__zzprivate_state.count > 0u ? &khronos_opencl2_base__zzprivate_state : 0;
}

/* The queue of the card the calling thread is on. */
static inline cl_command_queue khronos_opencl2_base__zzpackage_queue(void) {
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    return (s && khronos_opencl2_base__zzprivate_bound < s->count) ? s->queue[khronos_opencl2_base__zzprivate_bound] : 0;
}

/* ── THE LIVE LIST ───────────────────────────────────────────────────────────────────────────────────── */
static inline bool khronos_opencl2_base__zzprivate_keep(khronos_opencl2_base__state* s, void* at, size_t bytes, uint32_t card) {
    bool kept = true;
    sys_os__lock__take(&s->lock);
    if (s->live_count == s->live_room) {
        size_t room = s->live_room ? 2u * s->live_room : 64u;
        khronos_opencl2_base__allocation* grown =
            (khronos_opencl2_base__allocation*)realloc(s->live, room * sizeof(khronos_opencl2_base__allocation));
        if (grown) { s->live = grown; s->live_room = room; } else kept = false;
    }
    if (kept) {
        s->live[s->live_count].at = at; s->live[s->live_count].bytes = bytes; s->live[s->live_count].card = card;
        ++s->live_count;
        ++s->changed[card];
    }
    sys_os__lock__give(&s->lock);
    return kept;
}

/* The card that owns `at`: the allocation it falls inside. False for an address this family did not
 * allocate — a host buffer, say. */
static inline bool khronos_opencl2_base__zzpackage_owner(khronos_opencl2_base__state* s, const void* at, uint32_t* card) {
    bool found = false;
    sys_os__lock__take(&s->lock);
    for (size_t i = 0u; i < s->live_count && !found; ++i)
        if ((const char*)at >= (const char*)s->live[i].at && (const char*)at < (const char*)s->live[i].at + s->live[i].bytes) {
            *card = s->live[i].card; found = true;
        }
    sys_os__lock__give(&s->lock);
    return found;
}

static inline bool khronos_opencl2_base__zzprivate_forget(khronos_opencl2_base__state* s, void* at, uint32_t* card) {
    bool found = false;
    sys_os__lock__take(&s->lock);
    for (size_t i = 0u; i < s->live_count; ++i)
        if (s->live[i].at == at) {
            *card = s->live[i].card; s->live[i] = s->live[--s->live_count]; ++s->changed[*card]; found = true; break;
        }
    sys_os__lock__give(&s->lock);
    return found;
}

/* An allocation of either grain, on the bound card, kept on the list with it. */
static inline void* khronos_opencl2_base__zzprivate_allocate(size_t bytes, cl_svm_mem_flags grain) {
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    const uint32_t card = khronos_opencl2_base__zzprivate_bound;
    if (s == 0 || card >= s->count) return 0;
    cl_ulong most = 0u;
    const cl_svm_mem_flags large = (KHRONOS_OPENCL2_BASE__LARGE_FLAG != 0
                                    && clGetDeviceInfo(s->device[card], CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof most, &most, 0) == CL_SUCCESS
                                    && bytes > most) ? (cl_svm_mem_flags)KHRONOS_OPENCL2_BASE__LARGE_FLAG : 0u;
    void* at = clSVMAlloc(s->context[card], CL_MEM_READ_WRITE | grain | large, bytes ? bytes : 1u, 0u);
    if (at && !khronos_opencl2_base__zzprivate_keep(s, at, bytes ? bytes : 1u, card)) { clSVMFree(s->context[card], at); at = 0; }
    return at;
}

/* ⛳ ITS CARD'S QUEUE IS DRAINED FIRST: a kernel still queued may be using what is about to go, and
 *   `clSVMFree` does not wait for it. No other card's kernel can be using it — it is not in their context. */
static inline void khronos_opencl2_base__zzprivate_release(void* at) {
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    uint32_t card = 0u;
    if (s == 0 || at == 0 || !khronos_opencl2_base__zzprivate_forget(s, at, &card)) return;
    (void)clFinish(s->queue[card]);
    clSVMFree(s->context[card], at);
}

/* The queue a copy or a fill with these two ends goes to: the card that owns either end, the card side
 * first; the bound card's when neither is this family's. */
static inline cl_command_queue khronos_opencl2_base__zzprivate_queue_for(const void* first, const void* second) {
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    if (s == 0) return 0;
    uint32_t card = 0u;
    if (khronos_opencl2_base__zzpackage_owner(s, first, &card) || khronos_opencl2_base__zzpackage_owner(s, second, &card))
        return s->queue[card];
    return khronos_opencl2_base__zzpackage_queue();
}

/* ── THE DOORS ───────────────────────────────────────────────────────────────────────────────────────── */
static inline bool sys_khronos_opencl2_base__memory__allocate(void** at, size_t bytes) {
    *at = khronos_opencl2_base__zzprivate_allocate(bytes, 0);
    return *at != 0;
}

static inline void sys_khronos_opencl2_base__memory__free(void* at) { khronos_opencl2_base__zzprivate_release(at); }

static inline bool sys_khronos_opencl2_base__memory__zero(void* at, size_t bytes) {
    if (bytes == 0u) return true;
    cl_command_queue q = khronos_opencl2_base__zzprivate_queue_for(at, 0);
    const cl_uchar zero = 0u;
    return q && clEnqueueSVMMemFill(q, at, &zero, 1u, bytes, 0u, 0, 0) == CL_SUCCESS && clFinish(q) == CL_SUCCESS;
}

/* ⛳ BLOCKING, AND IN THE QUEUE OF THE CARD THAT OWNS THE CARD END: the copy waits for the work asked for
 *   before it on that card, as `hipMemcpy` does.
 * ⛳ A COPY OF NOTHING IS DONE, as `hipMemcpy`'s is: OpenCL refuses one (`CL_INVALID_VALUE`), and a caller's empty list —
 *   a chunk with no picks for the card's tier — then failed the whole program. */
static inline bool sys_khronos_opencl2_base__memory__read(void* to, const void* from, size_t bytes) {
    if (bytes == 0u) return true;
    cl_command_queue q = khronos_opencl2_base__zzprivate_queue_for(from, to);
    return q && clEnqueueSVMMemcpy(q, CL_TRUE, to, from, bytes, 0u, 0, 0) == CL_SUCCESS;
}

static inline bool sys_khronos_opencl2_base__memory__write(void* to, const void* from, size_t bytes) {
    if (bytes == 0u) return true;
    cl_command_queue q = khronos_opencl2_base__zzprivate_queue_for(to, from);
    return q && clEnqueueSVMMemcpy(q, CL_TRUE, to, from, bytes, 0u, 0, 0) == CL_SUCCESS;
}

/* ⭐ A LAUNCH THE RUNTIME REFUSED IS REMEMBERED UNTIL ITS DEVICE IS WAITED FOR (⚖ 2026-11-19, the code review's row 4).
 *   The wait after a refused launch reports nothing, and the door's output keeps the bytes it had: a program would go on
 *   over a buffer no kernel wrote. So the launch raises its device's flag, and the next `sys__device__completed` on that device
 *   answers false once, having waited: the engine raises that as a fault (`SYS__VERB_ABI__FAULT_WORK`), the program's
 *   turn ends in an error, and the machine stays up. A device's flag and not a thread's: the thread that collects a
 *   program's answer waits for each worker's device, and is not always the thread that launched there. */
static volatile unsigned int khronos_opencl2_base__zzprivate_launch_refused[KHRONOS_OPENCL2_BASE__DEVICES_MAX];
/* ⭐ THE CALLING THREAD'S QUEUED WORD (⚖ 2026-12-24, ▶ sys's `sys__release_defer`): set whenever this family queues work on
 *   a card for the calling thread — a launch, a fill, a copy queued — so the verb that called knows it returned before the
 *   card did its work; the engine clears it. A thread's, as a launch is the calling thread's. */
static __thread uint32_t khronos_opencl2_base__zzpackage_queued = 0u;
static inline uint32_t* sys_khronos_opencl2_base__device__queued_word(void) { return &khronos_opencl2_base__zzpackage_queued; }
static inline void khronos_opencl2_base__zzpackage_launch_refused(uint32_t card) {
    if (card < KHRONOS_OPENCL2_BASE__DEVICES_MAX) khronos_opencl2_base__zzprivate_launch_refused[card] = 1u;
}
static inline bool khronos_opencl2_base__zzprivate_launches_stood(uint32_t card) {
    if (card >= KHRONOS_OPENCL2_BASE__DEVICES_MAX || khronos_opencl2_base__zzprivate_launch_refused[card] == 0u) return true;
    khronos_opencl2_base__zzprivate_launch_refused[card] = 0u;
    return false;
}
static inline bool sys_khronos_opencl2_base__device__completed(void) {
    cl_command_queue q = khronos_opencl2_base__zzpackage_queue();
    const bool waited = q && clFinish(q) == CL_SUCCESS;
    return khronos_opencl2_base__zzprivate_launches_stood(khronos_opencl2_base__zzprivate_bound) && waited;
}

/* The side channel: a second queue on the same card, so a copy through it does not wait behind the work
 * in the card's own queue. */
static inline bool sys_khronos_opencl2_base__side_channel__open(void** channel) {
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    if (s == 0 || khronos_opencl2_base__zzprivate_bound >= s->count) return false;
    cl_int err = CL_SUCCESS;
    cl_command_queue q = clCreateCommandQueueWithProperties(s->context[khronos_opencl2_base__zzprivate_bound],
                                                            s->device[khronos_opencl2_base__zzprivate_bound], 0, &err);
    if (err != CL_SUCCESS) return false;
    *channel = (void*)q;
    return true;
}

static inline void sys_khronos_opencl2_base__side_channel__close(void* channel) {
    if (channel) (void)clReleaseCommandQueue((cl_command_queue)channel);
}

static inline bool sys_khronos_opencl2_base__side_channel__read(void* to, const void* from, size_t bytes, void* channel) {
    if (bytes == 0u) return true;
    return clEnqueueSVMMemcpy((cl_command_queue)channel, CL_TRUE, to, from, bytes, 0u, 0, 0) == CL_SUCCESS;
}

static inline bool sys_khronos_opencl2_base__side_channel__write(void* to, const void* from, size_t bytes, void* channel) {
    if (bytes == 0u) return true;
    return clEnqueueSVMMemcpy((cl_command_queue)channel, CL_TRUE, to, from, bytes, 0u, 0, 0) == CL_SUCCESS;
}

/* Mapped host RAM: one fine-grained allocation, whose address is the same for the host and the card. */
static inline bool sys_khronos_opencl2_base__host_ram__allocate_mapped(void** at, void** card_at, size_t bytes) {
    *at = khronos_opencl2_base__zzprivate_allocate(bytes, CL_MEM_SVM_FINE_GRAIN_BUFFER);
    *card_at = *at;
    return *at != 0;
}

static inline void sys_khronos_opencl2_base__host_ram__free(void* at) { khronos_opencl2_base__zzprivate_release(at); }

/* ⛔ OpenCL 2.0 cannot hand a kernel a pointer into RAM it did not allocate — that is fine-grained SYSTEM
 *   SVM, which the MI50's runtime does not offer — so this family answers no, and a caller copies. */
static inline bool sys_khronos_opencl2_base__host_ram__register(void* at, size_t bytes, void** card_at) {
    (void)at; (void)bytes; *card_at = 0;
    return false;
}
static inline void sys_khronos_opencl2_base__host_ram__unregister(void* at) { (void)at; }

static inline uint32_t sys_khronos_opencl2_base__device__count(void) {
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    return s ? (uint32_t)s->count : 0u;
}

/* ⭐ A CARD WHOSE COMPILER BUILDS NONE OF nn's DOORS IS REFUSED, the first time a thread binds it — at the boot — rather than
 *   taken for a card that answers nothing (`nn.cuh` asks it to build its cheapest door). Asked once a card; a card the
 *   boot never binds is never built for. */
static bool khronos_opencl2_base__zzpackage_card_builds(khronos_opencl2_base__state* s, uint32_t card);   /* nn.cuh */
static uint8_t khronos_opencl2_base__zzprivate_checked[KHRONOS_OPENCL2_BASE__DEVICES_MAX];
static uint8_t khronos_opencl2_base__zzprivate_refused[KHRONOS_OPENCL2_BASE__DEVICES_MAX];
static inline uint32_t sys_khronos_opencl2_base__device__bind(uint32_t index) {
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    if (s == 0 || index >= s->count) return 0u;
    if (!__atomic_load_n(&khronos_opencl2_base__zzprivate_checked[index], __ATOMIC_ACQUIRE)) {
        sys_os__lock__take(&s->lock);
        if (!khronos_opencl2_base__zzprivate_checked[index]) {
            khronos_opencl2_base__zzprivate_refused[index] = !khronos_opencl2_base__zzpackage_card_builds(s, index);
            if (khronos_opencl2_base__zzprivate_refused[index])
                fprintf(stderr, KHRONOS_OPENCL2_BASE__NAME ": card %u refused — its compiler builds none of nn's doors\n", index);
            __atomic_store_n(&khronos_opencl2_base__zzprivate_checked[index], 1u, __ATOMIC_RELEASE);
        }
        sys_os__lock__give(&s->lock);
    }
    if (khronos_opencl2_base__zzprivate_refused[index]) return 0u;
    khronos_opencl2_base__zzprivate_bound = index;
    return 1u;
}

static inline uint32_t sys_khronos_opencl2_base__device__bound(void) {
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    return (s && khronos_opencl2_base__zzprivate_bound < s->count) ? khronos_opencl2_base__zzprivate_bound : 0xFFFFFFFFu;
}

/* ── A FILE, INTO THIS FAMILY'S MEMORY — ⚖ *"sys door"*. ▶ `sys/cpu/silicon/file.cuh`. A card: through a bounce buffer and this family's own copy. */
static inline bool sys_khronos_opencl2_base__file__open(const char* path, uint64_t* handle) { return sys_base__file__open(path, handle); }
static inline void sys_khronos_opencl2_base__file__close(uint64_t handle) { sys_base__file__close(handle); }
static inline bool sys_khronos_opencl2_base__file__read(uint64_t handle, uint64_t offset, uint64_t bytes, void* to) {
    return sys_base__file__read_through(handle, offset, bytes, to, sys_khronos_opencl2_base__memory__write);
}

/* ── DIRECT ACCESS AND MARKS — not answered by this family: no device reads another's memory here, and a caller that
 * needs either refuses. */
static inline bool sys_khronos_opencl2_base__device__peer_access(uint32_t other) { (void)other; return false; }
static inline bool sys_khronos_opencl2_base__mark__open(void** mark) { (void)mark; return false; }
static inline void sys_khronos_opencl2_base__mark__close(void* mark) { (void)mark; }
static inline bool sys_khronos_opencl2_base__mark__record(void* mark) { (void)mark; return false; }
static inline bool sys_khronos_opencl2_base__mark__wait(void* mark) { (void)mark; return false; }
/* No marks, so a queued copy is the side channel's own, done when the call returns. */
static inline bool sys_khronos_opencl2_base__side_channel__write_queued(void* to, const void* from, size_t bytes, void* channel) {
    return sys_khronos_opencl2_base__side_channel__write(to, from, bytes, channel);
}
static inline bool sys_khronos_opencl2_base__side_channel__read_queued(void* to, const void* from, size_t bytes, void* channel) {
    return sys_khronos_opencl2_base__side_channel__read(to, from, bytes, channel);
}
static inline bool sys_khronos_opencl2_base__side_channel__mark_record(void* mark, void* channel) { (void)mark; (void)channel; return false; }
static inline bool sys_khronos_opencl2_base__mark__reached(void* mark) { (void)mark; return false; }

/* ── A REGION OF THE CARD'S MEMORY (v4 part 3, R2; ▶ sys's `contracts/abi/gpu.cuh`) ────────────────────────────────────
 * The bound card's whole memory, the largest one allocation (`CL_DEVICE_MAX_MEM_ALLOC_SIZE`: a region larger is several
 * pieces) and the alignment of a buffer's base (`CL_DEVICE_MEM_BASE_ADDR_ALIGN`, in bits). What is free: AMD's runtime says
 * (`cl_amd_device_attribute_query`'s CL_DEVICE_GLOBAL_FREE_MEMORY_AMD, KiB); elsewhere OpenCL does not, and the whole card is
 * taken for free — `ASSUMED`: another program holding the card falsifies it, and the allocation then refuses (MENR). An
 * address in a piece is an SVM pointer, so a carve is an offset from it — no sub-buffer is made. The free wait: the card's
 * queue finished (`clFinish`). */
#define KHRONOS_OPENCL2_BASE__GLOBAL_FREE_MEMORY_AMD 0x4039
static inline bool sys_khronos_opencl2_base__memory__card_room(uint64_t* free_bytes, uint64_t* total_bytes, uint64_t* piece_most,
                                                               uint64_t* alignment) {
    khronos_opencl2_base__state* s = khronos_opencl2_base__zzpackage_up();
    const uint32_t card = khronos_opencl2_base__zzprivate_bound;
    if (s == 0 || card >= s->count) return false;
    cl_ulong total = 0u, most = 0u;
    cl_uint align_bits = 0u;
    if (clGetDeviceInfo(s->device[card], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof total, &total, 0) != CL_SUCCESS
        || clGetDeviceInfo(s->device[card], CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof most, &most, 0) != CL_SUCCESS
        || clGetDeviceInfo(s->device[card], CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof align_bits, &align_bits, 0) != CL_SUCCESS)
        return false;
    size_t free_kib[2] = {0u, 0u};
    const bool said = clGetDeviceInfo(s->device[card], KHRONOS_OPENCL2_BASE__GLOBAL_FREE_MEMORY_AMD, sizeof free_kib, free_kib, 0)
                      == CL_SUCCESS && free_kib[0] != 0u;
    *free_bytes = said ? (uint64_t)free_kib[0] * 1024u : (uint64_t)total;
    *total_bytes = (uint64_t)total;
    *piece_most = (uint64_t)most;
    *alignment = align_bits / 8u > 256u ? (uint64_t)(align_bits / 8u) : 256u;
    return true;
}
static inline bool sys_khronos_opencl2_base__device__idle(void) {
    cl_command_queue q = khronos_opencl2_base__zzpackage_queue();
    return q != 0 && clFinish(q) == CL_SUCCESS;
}

/* ── ⭐ THE STEPS: WHAT THE LATE RELEASER FREES A CARD'S REGION BY (v4 part 3, M4; ▶ sys's `cpu/region.cuh`) ──────────────
 * A step is a marker enqueued on the bound card's queue (`clEnqueueMarkerWithWaitList`, flushed so it is submitted), numbered
 * from 1 a card — the one queue holds every launch and queued copy of this family; a side channel's copies wait for
 * themselves. Step k is reached once its marker's `CL_EVENT_COMMAND_EXECUTION_STATUS` is `CL_COMPLETE` (or an error: a
 * marker that failed will not complete). A card keeps its steps in a ring; a step past its room waits for the oldest. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_STEPS 64u
typedef struct khronos_opencl2_base__card_steps {
    cl_event marker[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STEPS];
    uint64_t marked;                                                                    /* the last step numbered */
    uint64_t reached;                                                                   /* the last step known reached */
} khronos_opencl2_base__card_steps;
static khronos_opencl2_base__card_steps khronos_opencl2_base__zzprivate_steps[KHRONOS_OPENCL2_BASE__DEVICES_MAX];
static sys_os__lock khronos_opencl2_base__zzprivate_steps_lock = SYS_OS__LOCK_INIT;

/* The oldest step not known reached, waited for (`wait`) or asked (no wait): true once it is reached. Under the lock. */
static inline bool khronos_opencl2_base__zzprivate_step_reached(khronos_opencl2_base__card_steps* s, bool wait) {
    const unsigned k = (unsigned)((s->reached + 1u) % KHRONOS_OPENCL2_BASE__ZZPRIVATE_STEPS);
    cl_event e = s->marker[k];
    if (e != 0) {
        if (wait) (void)clWaitForEvents(1u, &e);
        cl_int status = CL_QUEUED;
        if (clGetEventInfo(e, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof status, &status, 0) == CL_SUCCESS
            && status > CL_COMPLETE) return false;
        (void)clReleaseEvent(e);
        s->marker[k] = 0;
    }
    s->reached += 1u;
    return true;
}
static inline bool sys_khronos_opencl2_base__step__mark(uint64_t* step) {
    cl_command_queue q = khronos_opencl2_base__zzpackage_queue();
    const uint32_t card = khronos_opencl2_base__zzprivate_bound;
    if (q == 0 || card >= KHRONOS_OPENCL2_BASE__DEVICES_MAX) return false;
    khronos_opencl2_base__card_steps* s = &khronos_opencl2_base__zzprivate_steps[card];
    sys_os__lock__take(&khronos_opencl2_base__zzprivate_steps_lock);
    if (s->marked - s->reached >= KHRONOS_OPENCL2_BASE__ZZPRIVATE_STEPS - 1u)
        (void)khronos_opencl2_base__zzprivate_step_reached(s, true);                  /* the ring full: its oldest waited for */
    const unsigned k = (unsigned)((s->marked + 1u) % KHRONOS_OPENCL2_BASE__ZZPRIVATE_STEPS);
    cl_event e = 0;
    const bool marked = clEnqueueMarkerWithWaitList(q, 0u, 0, &e) == CL_SUCCESS && clFlush(q) == CL_SUCCESS;
    if (marked) {
        s->marker[k] = e;
        s->marked += 1u;
        *step = s->marked;
    } else if (e != 0) {
        (void)clReleaseEvent(e);
    }
    sys_os__lock__give(&khronos_opencl2_base__zzprivate_steps_lock);
    return marked;
}
static inline bool sys_khronos_opencl2_base__step__completed(uint64_t* step) {
    const uint32_t card = khronos_opencl2_base__zzprivate_bound;
    if (card >= KHRONOS_OPENCL2_BASE__DEVICES_MAX) return false;
    khronos_opencl2_base__card_steps* s = &khronos_opencl2_base__zzprivate_steps[card];
    sys_os__lock__take(&khronos_opencl2_base__zzprivate_steps_lock);
    while (s->reached < s->marked && khronos_opencl2_base__zzprivate_step_reached(s, false)) {}
    *step = s->reached;
    sys_os__lock__give(&khronos_opencl2_base__zzprivate_steps_lock);
    return true;
}
static inline bool sys_khronos_opencl2_base__step__wait(uint64_t step) {
    const uint32_t card = khronos_opencl2_base__zzprivate_bound;
    if (card >= KHRONOS_OPENCL2_BASE__DEVICES_MAX) return false;
    khronos_opencl2_base__card_steps* s = &khronos_opencl2_base__zzprivate_steps[card];
    sys_os__lock__take(&khronos_opencl2_base__zzprivate_steps_lock);
    while (s->reached < step && s->reached < s->marked) (void)khronos_opencl2_base__zzprivate_step_reached(s, true);
    sys_os__lock__give(&khronos_opencl2_base__zzprivate_steps_lock);
    return true;
}

#endif /* SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL2_BASE_SYS_CUH */
