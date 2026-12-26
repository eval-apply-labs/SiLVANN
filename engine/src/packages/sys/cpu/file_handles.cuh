#ifndef SILVANN__PACKAGES_SYS_CPU_FILE_HANDLES_CUH
#define SILVANN__PACKAGES_SYS_CPU_FILE_HANDLES_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdbool.h>
#include <stdint.h>
#include "../../../operating_systems/os.cuh"   /* the lock the list is kept under */

/* ══ THE FILE HANDLES A PROGRAM HOLDS — EACH ONE `sys__file__open` ANSWERED (v4 part 3, R1's sweep) ════════════════════════
 * A handle reaches a program as an int, and an int a program can write. So every word that takes one — close, map, read,
 * size, nn's reads — asks this list first: a handle `sys__file__open` answered and nobody closed, or a refusal (OPCT). A
 * number a program made up names no file, though it would name one of the process's descriptors to the system. The list
 * is the module's own, at the words: a family's doors open the file and never see it. */
#define SYS_BASE__FILE__HANDLES_MAX 4096u

static uint64_t     sys_base__file__zzprivate_handles[SYS_BASE__FILE__HANDLES_MAX];
static unsigned     sys_base__file__zzprivate_count = 0u;
static sys_os__lock sys_base__file__zzprivate_lock = SYS_OS__LOCK_INIT;

/* A handle `sys__file__open` answered, put on the list: false where the list is full (the open is refused). */
static inline bool sys_base__file__issue(uint64_t handle) {
    sys_os__lock__take(&sys_base__file__zzprivate_lock);
    const bool room = sys_base__file__zzprivate_count < SYS_BASE__FILE__HANDLES_MAX;
    if (room) sys_base__file__zzprivate_handles[sys_base__file__zzprivate_count++] = handle;
    sys_os__lock__give(&sys_base__file__zzprivate_lock);
    return room;
}

/* Whether a program's number is a handle on the list. */
static inline bool sys_base__file__issued(uint64_t handle) {
    if (handle == 0ull) return false;
    sys_os__lock__take(&sys_base__file__zzprivate_lock);
    bool found = false;
    for (unsigned i = 0u; !found && i < sys_base__file__zzprivate_count; ++i) found = sys_base__file__zzprivate_handles[i] == handle;
    sys_os__lock__give(&sys_base__file__zzprivate_lock);
    return found;
}

/* A handle taken off the list as it is closed: false where it was not on it (the close is refused). */
static inline bool sys_base__file__withdraw(uint64_t handle) {
    sys_os__lock__take(&sys_base__file__zzprivate_lock);
    bool found = false;
    for (unsigned i = 0u; !found && i < sys_base__file__zzprivate_count; ++i)
        if (sys_base__file__zzprivate_handles[i] == handle) {
            sys_base__file__zzprivate_handles[i] = sys_base__file__zzprivate_handles[--sys_base__file__zzprivate_count];
            found = true;
        }
    sys_os__lock__give(&sys_base__file__zzprivate_lock);
    return found;
}

#endif /* SILVANN__PACKAGES_SYS_CPU_FILE_HANDLES_CUH */
