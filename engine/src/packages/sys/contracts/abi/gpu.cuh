#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_ABI_GPU_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_ABI_GPU_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>

/* ══ ⭐⭐⭐ sys's DOORS — WHAT sys ASKS OF EVERY FAMILY ══════════════════════════════════════════════════
 *
 * ⚖ *"i do wonder if card is actually more correctly described as the sys doors"*. Every package lists the
 * functions it needs a family to provide, and this is `sys`'s list: memory, copies, waiting for the work,
 * the side channel, and which device the calling thread is on. The program keeps one family per id and
 * calls through the table the one a machine names. ▶ `cpu/silicon/silicon_family.cuh` for the program's side.
 *
 * ⭐⭐ THIS IS THE MANIFEST FOR A SILICON PORTER. ⚖ *"let's keep it there as a manifest for silicon
 * porters"*. `cpu.cuh` beside it is what a program outside the language may CALL; this is what a family
 * must IMPLEMENT — every package's `contracts/abi/gpu.cuh` together, against the version and table in
 * `silicon_family.cuh` — and the families that do are the tree's `silicon_families/`. Adding a vendor, or a
 * family for a new ROCm or CUDA generation, is a folder there that fills these lists, and nothing else.
 *
 * ⭐⭐ IT NEEDS NO TYPE SURGERY BECAUSE OF A PROPERTY OF THE SEAM: `MEASURED` — of the operations, **not
 * one names a vendor type.** Every parameter is `void*`, `const void*`, `size_t`, `uint32_t` or `bool`, so a
 * table of pointers over them compiles on either side of the boundary; a single `hipStream_t` in a
 * signature would make this a redesign instead.
 * ⭐⭐⭐ AND THAT IS WHAT LETS A HOST TRANSLATION UNIT EXIST AT ALL. `#define __device__` rewrites HIP's own
 * runtime headers — `MEASURED`, 17 of 20 errors inside `amd_device_functions.h` — so a host translation
 * unit cannot include a vendor. Behind this table it never needs to: the implementations live in their
 * own translation unit and arrive as pointers.
 * ⛳ ONE TABLE PER FAMILY, NOT ONE PER DEVICE: which device an operation acts on is the one the calling
 * thread bound with `sys__device__bind`, which answers for the calling thread only, as both vendors' runtimes do.
 * ⚠ `bool` IS NOT YET THE BOUNDARY'S TYPE. A C `_Bool` and a C++ `bool` agree on every compiler this tree
 * builds with, and that is what a door relies on as it crosses into a family's own library; the boundary's
 * rule is a fixed-width status, owed to these rows.
 *
 * ── THE ROW ──────────────────────────────────────────────────────────────────────────────────────────
 * Every package's door list has this shape: `X(PKG, RETURN, NAME, FUNCTION, (PARAMETERS))`. The FUNCTION
 * is what the family defines for the door. A door is `sys__<object>__<method>`, and `sys`'s are each family's own,
 * `sys_<family>__<object>__<method>` — `sys_amd_rocm_base__memory__allocate` — named here through
 * `SYS__SILICON_FAMILY__OF_THIS`, which resolves in the translation unit that builds a family — it defines
 * `SYS__SILICON_FAMILY__THIS` first. sys has no answer of its own to put in their place: memory, copies and devices
 * are the family's runtime's, so a family that leaves one out does not build. */
#define SYS__SILICON_FAMILY__ZZPRIVATE_NAME2(FAMILY, WHAT)  FAMILY##__##WHAT
#define SYS__SILICON_FAMILY__ZZPRIVATE_NAME(FAMILY, WHAT)   SYS__SILICON_FAMILY__ZZPRIVATE_NAME2(FAMILY, WHAT)
#define SYS__SILICON_FAMILY__ZZPRIVATE_DOOR2(FAMILY, WHAT)  sys_##FAMILY##__##WHAT
#define SYS__SILICON_FAMILY__ZZPRIVATE_DOOR(FAMILY, WHAT)   SYS__SILICON_FAMILY__ZZPRIVATE_DOOR2(FAMILY, WHAT)
#define SYS__SILICON_FAMILY__OF_THIS(WHAT) \
    SYS__SILICON_FAMILY__ZZPRIVATE_DOOR(SYS__SILICON_FAMILY__THIS, WHAT)

#define sys__CONTRACT__DOORS(X, PKG) \
    X(PKG, bool,     sys__memory__allocate,           SYS__SILICON_FAMILY__OF_THIS(memory__allocate),           (void** at, size_t bytes)) \
    X(PKG, void,     sys__memory__free,               SYS__SILICON_FAMILY__OF_THIS(memory__free),               (void* at)) \
    X(PKG, bool,     sys__memory__zero,               SYS__SILICON_FAMILY__OF_THIS(memory__zero),               (void* at, size_t bytes)) \
    X(PKG, bool,     sys__memory__read,               SYS__SILICON_FAMILY__OF_THIS(memory__read),               (void* to, const void* from, size_t bytes)) \
    X(PKG, bool,     sys__memory__write,              SYS__SILICON_FAMILY__OF_THIS(memory__write),              (void* to, const void* from, size_t bytes)) \
    X(PKG, bool,     sys__device__completed,          SYS__SILICON_FAMILY__OF_THIS(device__completed),          (void)) \
    X(PKG, bool,     sys__side_channel__open,         SYS__SILICON_FAMILY__OF_THIS(side_channel__open),         (void** channel)) \
    X(PKG, void,     sys__side_channel__close,        SYS__SILICON_FAMILY__OF_THIS(side_channel__close),        (void* channel)) \
    X(PKG, bool,     sys__side_channel__read,         SYS__SILICON_FAMILY__OF_THIS(side_channel__read),         (void* to, const void* from, size_t bytes, void* channel)) \
    X(PKG, bool,     sys__side_channel__write,        SYS__SILICON_FAMILY__OF_THIS(side_channel__write),        (void* to, const void* from, size_t bytes, void* channel)) \
    X(PKG, bool,     sys__host_ram__allocate_mapped,  SYS__SILICON_FAMILY__OF_THIS(host_ram__allocate_mapped),  (void** at, void** card_at, size_t bytes)) \
    X(PKG, void,     sys__host_ram__free,             SYS__SILICON_FAMILY__OF_THIS(host_ram__free),             (void* at)) \
    X(PKG, uint32_t, sys__device__count,              SYS__SILICON_FAMILY__OF_THIS(device__count),              (void)) \
    X(PKG, uint32_t, sys__device__bind,               SYS__SILICON_FAMILY__OF_THIS(device__bind),               (uint32_t index)) \
    X(PKG, uint32_t, sys__device__bound,              SYS__SILICON_FAMILY__OF_THIS(device__bound),              (void)) \
    X(PKG, bool,     sys__host_ram__register,         SYS__SILICON_FAMILY__OF_THIS(host_ram__register),         (void* at, size_t bytes, void** card_at)) \
    X(PKG, void,     sys__host_ram__unregister,       SYS__SILICON_FAMILY__OF_THIS(host_ram__unregister),       (void* at)) \
    X(PKG, bool,     sys__file__open,                 SYS__SILICON_FAMILY__OF_THIS(file__open),                 (const char* path, uint64_t* handle)) \
    X(PKG, void,     sys__file__close,                SYS__SILICON_FAMILY__OF_THIS(file__close),                (uint64_t handle)) \
    X(PKG, bool,     sys__file__read,                 SYS__SILICON_FAMILY__OF_THIS(file__read),                 (uint64_t handle, uint64_t offset, uint64_t bytes, void* to)) \
    X(PKG, bool,     sys__device__peer_access,        SYS__SILICON_FAMILY__OF_THIS(device__peer_access),        (uint32_t other)) \
    X(PKG, bool,     sys__mark__open,                 SYS__SILICON_FAMILY__OF_THIS(mark__open),                 (void** mark)) \
    X(PKG, void,     sys__mark__close,                SYS__SILICON_FAMILY__OF_THIS(mark__close),                (void* mark)) \
    X(PKG, bool,     sys__mark__record,               SYS__SILICON_FAMILY__OF_THIS(mark__record),               (void* mark)) \
    X(PKG, bool,     sys__mark__wait,                 SYS__SILICON_FAMILY__OF_THIS(mark__wait),                 (void* mark)) \
    X(PKG, bool,     sys__side_channel__write_queued, SYS__SILICON_FAMILY__OF_THIS(side_channel__write_queued), (void* to, const void* from, size_t bytes, void* channel)) \
    X(PKG, bool,     sys__side_channel__read_queued,  SYS__SILICON_FAMILY__OF_THIS(side_channel__read_queued),  (void* to, const void* from, size_t bytes, void* channel)) \
    X(PKG, bool,     sys__side_channel__mark_record,  SYS__SILICON_FAMILY__OF_THIS(side_channel__mark_record),  (void* mark, void* channel)) \
    X(PKG, bool,     sys__mark__reached,              SYS__SILICON_FAMILY__OF_THIS(mark__reached),              (void* mark)) \
    X(PKG, bool,     sys__memory__card_room,          SYS__SILICON_FAMILY__OF_THIS(memory__card_room),          (uint64_t* free_bytes, uint64_t* total_bytes, uint64_t* piece_most, uint64_t* alignment)) \
    X(PKG, bool,     sys__device__idle,               SYS__SILICON_FAMILY__OF_THIS(device__idle),               (void)) \
    X(PKG, bool,     sys__step__mark,                 SYS__SILICON_FAMILY__OF_THIS(step__mark),                 (uint64_t* step)) \
    X(PKG, bool,     sys__step__completed,            SYS__SILICON_FAMILY__OF_THIS(step__completed),            (uint64_t* step)) \
    X(PKG, bool,     sys__step__wait,                 SYS__SILICON_FAMILY__OF_THIS(step__wait),                 (uint64_t step)) \
    X(PKG, uint32_t*, sys__device__queued_word,       SYS__SILICON_FAMILY__OF_THIS(device__queued_word),        (void))

/* What each door does, in the order of the list:
 *     sys__memory__allocate / sys__memory__free       memory on the card
 *     sys__memory__zero                               zero a range of it
 *     sys__memory__read / sys__memory__write          card -> RAM / RAM -> card, and wait
 *     sys__device__completed                          wait for all work queued on the card
 *     sys__side_channel__open / _close                a second queue whose copies do not wait behind compute —
 *     sys__side_channel__read / _write                how the host talks to a machine that is still working;
 *                                                     each copy still waits for itself
 *     sys__host_ram__allocate_mapped                  RAM the card can also WRITE: page-locked, so copies through it
 *                                                     run at the bus's rate, and mapped, so a kernel can store into
 *                                                     it — `*at` is where the program reads it, `*card_at` where a
 *                                                     kernel writes it. ~4.7 us for a kernel's answer to land against
 *                                                     ~27 us to launch and copy it back (`MEASURED`,
 *                                                     `measurements/2026-09-25_S108_readback_split.md`). The only
 *                                                     kind of pinned RAM: plain pinned measured the same at every size
 *                                                     (`measurements/2026-09-25_S108_pinned_vs_mapped.md`)
 *     sys__host_ram__free                             gives it back
 *     sys__device__count                              how many devices of this family the machine has; zero is how a
 *                                                     worker learns there is nothing to take over
 *     sys__device__bind / sys__device__bound          make device `index` the CALLING THREAD's, answering 1 or 0 /
 *                                                     which device the calling thread is on
 *     sys__host_ram__register                         make RAM the program already holds writable by the bound card:
 *                                                     page-locked and mapped, `*card_at` where a kernel writes it.
 *                                                     ⛔ A PLAIN ALLOCATION IS NOT: `MEASURED` on the MI50, a
 *                                                     kernel storing into `malloc`ed memory stops the process with
 *                                                     "Memory access fault … Page not present"; the same memory
 *                                                     registered is written, and the card sees it at the same address.
 *                                                     A family that cannot answers false, and a caller copies instead
 *     sys__host_ram__unregister                       gives the registration back; the memory stays the program's
 *     sys__file__open / sys__file__close              a file, read-only, as a handle (never zero) — ⚖ *"sys door"*,
 *                                                     for the expert LRU's disk tier
 *     sys__file__read                                 `bytes` of it at `offset` into THIS family's memory at `to`: straight
 *                                                     in where the program shares that memory, through a bounce buffer
 *                                                     and `sys__memory__write` on a card. ▶ `sys/cpu/silicon/file.cuh`
 *     sys__device__peer_access                        whether the bound device reads and writes device `other`'s memory
 *                                                     directly — a kernel on it given an address of `other`'s memory
 *                                                     loads and stores there, with no copy through RAM — and, when it
 *                                                     can, that access turned on. Asked from each side of a pair: it is
 *                                                     one direction. ⚖ *"tensor parallelism requires DMA"*: a family that
 *                                                     cannot answers false, and the caller refuses rather than staging
 *                                                     through RAM. A device of a family whose memory is the machine's
 *                                                     own answers true for every other device of it
 *     sys__mark__open / sys__mark__close              a point that can be placed in the bound device's queue of work, on
 *                                                     that device; one device's mark may be waited for by another's queue
 *     sys__mark__record                               place the mark after everything queued on the bound device so far:
 *                                                     it is reached when that work is done. The caller does not wait
 *     sys__mark__wait                                 the bound device's queue waits, on the device, until the mark's
 *                                                     latest recording is reached — work queued after this call starts
 *                                                     only then. The caller does not wait. The mark may be another
 *                                                     device's. ⛳ It waits for the recording made BEFORE this call: a
 *                                                     recording another thread has not made yet is not waited for, so
 *                                                     the caller orders the two calls itself. A family whose work is
 *                                                     done when the call that asked returns has nothing to order: its
 *                                                     marks are tokens and both calls are true at once
 *     sys__side_channel__write_queued / _read_queued  a copy queued on a side channel, NOT waited for: the caller keeps
 *                                                     `from` and `to` as they are until a mark recorded on that channel
 *                                                     after it is reached. ⛳ A family without marks (`sys__mark__open` false)
 *                                                     has done the copy when the call returns
 *     sys__side_channel__mark_record                  place the mark after everything queued on the side channel so far.
 *                                                     The caller does not wait
 *     sys__mark__reached                              the CALLER waits until the mark's latest recording is reached —
 *                                                     the one made before this call, as `sys__mark__wait`
 *     sys__memory__card_room                          what a REGION of the bound card's memory is made of (v4 part 3, R2;
 *                                                     ▶ `cpu/region.cuh`): the bytes free on it now and its whole memory,
 *                                                     the largest one allocation it takes — a region larger is several,
 *                                                     each at most that — and the alignment every allocation starts on,
 *                                                     which a carve rounds to (256 at least, sys rounds up to it). HIP:
 *                                                     `hipMemGetInfo`, the whole card, `textureAlignment`; CUDA the same
 *                                                     names with `cuda`; OpenCL: `CL_DEVICE_MAX_MEM_ALLOC_SIZE` and
 *                                                     `CL_DEVICE_MEM_BASE_ADDR_ALIGN` (bits, so / 8). A family with no
 *                                                     memory of a card's — the processors' — answers false, and a card's
 *                                                     region is refused there (MECL). The region's pieces are then
 *                                                     `sys__memory__allocate`'s and `sys__memory__free`'s
 *     sys__device__idle                               the CALLER waits until everything queued on the bound device is done
 *                                                     — every queue, the side channels' too — with nothing else asked or
 *                                                     answered: what a card region's release waits on before its memory is
 *                                                     freed (a launch over it may still be queued). Unlike
 *                                                     `sys__device__completed` it neither reads mapped RAM back nor answers
 *                                                     a refused launch, which stays for the program's own wait. HIP
 *                                                     `hipDeviceSynchronize`, CUDA `cudaDeviceSynchronize`, OpenCL
 *                                                     `clFinish` on the card's queue; true at once where work is done
 *                                                     when the call that asked for it returns
 *     sys__step__mark                                 THE LATE RELEASER'S STEP (v4 part 3, M4; ▶ `cpu/region.cuh`): a mark
 *                                                     placed after everything queued on the bound device so far — every
 *                                                     queue of it, its compute queue and each side channel open on it —
 *                                                     and its number in `*step`, the bound device's steps numbered from 1.
 *                                                     The caller does not wait. False where the family has no marks: a
 *                                                     release then waits for the whole device (`sys__device__idle`)
 *     sys__step__completed                            the bound device's last step reached, in `*step` (0 for none),
 *                                                     every step before it reached too — asked of each mark without
 *                                                     waiting (HIP `hipEventQuery`, CUDA `cudaEventQuery`, OpenCL the
 *                                                     marker's `CL_EVENT_COMMAND_EXECUTION_STATUS`)
 *     sys__step__wait                                 the CALLER waits until the bound device's step `step` is reached
 *     sys__device__queued_word                        the calling thread's QUEUED WORD (⚖ 2026-12-24, ▶ `sys__release_defer`):
 *                                                     the family sets it to non-zero whenever it queues work on a card
 *                                                     for the calling thread — a launch, a fill, a copy queued — and
 *                                                     the caller clears it; null where the family queues none (the
 *                                                     processors, the host: their work is done when the call returns) */

#define SYS__DISPATCHER__ZZPRIVATE_FIELD(PKG, RET, NAME, FN, PARAMS)  RET (*NAME) PARAMS;
typedef struct sys__dispatcher {
    uint32_t size;                                   /* sizeof this table as the family built it */
    sys__CONTRACT__DOORS(SYS__DISPATCHER__ZZPRIVATE_FIELD, sys)
} sys__dispatcher;
#undef SYS__DISPATCHER__ZZPRIVATE_FIELD

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_ABI_GPU_CUH */
