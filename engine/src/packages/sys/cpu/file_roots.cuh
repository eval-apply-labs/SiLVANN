#ifndef SILVANN__PACKAGES_SYS_CPU_FILE_ROOTS_CUH
#define SILVANN__PACKAGES_SYS_CPU_FILE_ROOTS_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../../operating_systems/os.cuh"   /* a path resolved, and the lock the roots are kept under */
#include "../contracts/objects/file.cuh"       /* the words a write is refused with */

/* ══ THE FOLDERS A PROGRAM MAY READ AND WRITE UNDER — `sys__file__open`'S AND `sys__file__write`'S FENCE (v4 part 3;
 * ⚖ 2026-12-23, the starting sheet §8.8 and §8b.1) ══
 * The host's start names them in `boot_commands` — the model folder where a model is stood up, the experts' folders a
 * boot names elsewhere, a workspace where the boot has one — as `sys__file__root_<i>__hex:<the path's bytes in hex>`, and
 * sys's host init resolves each one here. A path is resolved before it is compared — every `.`, `..` and link followed,
 * the folder a file would be made in where it is not there yet — and is opened or written only inside a root; anything
 * else is refused (SFFN). No root named, no file opened and none written. A link the path ends in that leads nowhere is
 * refused too: the file it names is not where the path says. */
#define SYS_BASE__FILE__ROOTS_MAX 8u
#define SYS_BASE__FILE__PATH_MAX  4096u
#define SYS_BASE__FILE__KEY_ROOT_PREFIX "sys__file__root_"
#define SYS_BASE__FILE__KEY_TAIL_HEX    "__hex"

static char         sys_base__file__zzprivate_roots[SYS_BASE__FILE__ROOTS_MAX][SYS_BASE__FILE__PATH_MAX];
static sys_os__lock sys_base__file__zzprivate_roots_lock = SYS_OS__LOCK_INIT;

/* Root `i` named by the host: `hex` the path's bytes in hex, `hex_length` its digits; 0 digits clears it. False where the
 * digits are not a path (the boot is refused); a path that names no folder here leaves the root empty — nothing is
 * written under a folder that is not there. */
static inline bool sys_base__file__zzpackage_root(unsigned i, const char* hex, uint64_t hex_length) {
    if (i >= SYS_BASE__FILE__ROOTS_MAX) return false;
    char path[SYS_BASE__FILE__PATH_MAX], resolved[SYS_BASE__FILE__PATH_MAX];
    resolved[0] = '\0';
    if (hex_length != 0ull) {
        if (hex_length % 2ull != 0ull || hex_length / 2ull >= SYS_BASE__FILE__PATH_MAX) return false;
        for (uint64_t at = 0ull; at < hex_length; at += 2ull) {
            unsigned byte = 0u;
            for (unsigned k = 0u; k < 2u; ++k) {
                const char c = hex[at + k];
                const unsigned digit = c >= '0' && c <= '9' ? (unsigned)(c - '0')
                                     : c >= 'a' && c <= 'f' ? (unsigned)(c - 'a' + 10)
                                     : c >= 'A' && c <= 'F' ? (unsigned)(c - 'A' + 10) : 16u;
                if (digit == 16u) return false;
                byte = byte * 16u + digit;
            }
            if (byte == 0u) return false;
            path[at / 2ull] = (char)byte;
        }
        path[hex_length / 2ull] = '\0';
        if (!sys_os__path__is_directory(path) || !sys_os__path__resolve(path, resolved, sizeof resolved)) resolved[0] = '\0';
    }
    sys_os__lock__take(&sys_base__file__zzprivate_roots_lock);
    memcpy(sys_base__file__zzprivate_roots[i], resolved, strlen(resolved) + 1u);
    sys_os__lock__give(&sys_base__file__zzprivate_roots_lock);
    return true;
}

/* The machine down: no root, so a machine booted again in the same process reads and writes only where its own boot says. */
static inline void sys_base__file__zzpackage_roots_clear(void) {
    sys_os__lock__take(&sys_base__file__zzprivate_roots_lock);
    for (unsigned i = 0u; i < SYS_BASE__FILE__ROOTS_MAX; ++i) sys_base__file__zzprivate_roots[i][0] = '\0';
    sys_os__lock__give(&sys_base__file__zzprivate_roots_lock);
}

/* Whether a separator ends a path's part: `/`, and Windows' `\`. */
static inline bool sys_base__file__zzprivate_separator(char c) {
    return c == '/' || c == '\\';
}

/* Whether `resolved` lies inside a root: the root itself, or a path below it. */
static inline bool sys_base__file__zzprivate_inside(const char* resolved) {
    const size_t length = strlen(resolved);
    bool inside = false;
    sys_os__lock__take(&sys_base__file__zzprivate_roots_lock);
    for (unsigned i = 0u; !inside && i < SYS_BASE__FILE__ROOTS_MAX; ++i) {
        const char* root = sys_base__file__zzprivate_roots[i];
        const size_t n = strlen(root);
        if (n == 0u || n > length || memcmp(root, resolved, n) != 0) continue;
        inside = length == n || sys_base__file__zzprivate_separator(resolved[n]) || sys_base__file__zzprivate_separator(root[n - 1u]);
    }
    sys_os__lock__give(&sys_base__file__zzprivate_roots_lock);
    return inside;
}

/* ⭐ WHERE `path` LEADS, AND WHETHER A PROGRAM MAY OPEN OR WRITE IT: 0 with the resolved path in `resolved`, or the refusal
 * — a folder the file would be in that is not there (SFWR), or a place outside every root, or a link that leads nowhere
 * (SFFN). A file there already is resolved whole (a link followed to its file); a file not there yet is its folder
 * resolved and its name after it — never `.` or `..`. */
static inline uint64_t sys_base__file__target(const char* path, char* resolved) {
    if (sys_os__path__named(path)) {
        if (!sys_os__path__resolve(path, resolved, SYS_BASE__FILE__PATH_MAX)) return SYS__FILE__FAULT_FENCED;
    } else {
        const size_t length = strlen(path);
        size_t cut = length;
        while (cut > 0u && !sys_base__file__zzprivate_separator(path[cut - 1u])) --cut;
        const char* name = path + cut;
        const size_t name_length = length - cut;
        if (name_length == 0u || (name_length == 1u && name[0] == '.') || (name_length == 2u && name[0] == '.' && name[1] == '.'))
            return SYS__FILE__FAULT_WRITE;
        char folder[SYS_BASE__FILE__PATH_MAX];
        if (cut == 0u) { folder[0] = '.'; folder[1] = '\0'; }
        else if (cut == 1u) { folder[0] = path[0]; folder[1] = '\0'; }
        else { memcpy(folder, path, cut - 1u); folder[cut - 1u] = '\0'; }
        if (!sys_os__path__is_directory(folder) || !sys_os__path__resolve(folder, resolved, SYS_BASE__FILE__PATH_MAX))
            return SYS__FILE__FAULT_WRITE;
        const size_t made = strlen(resolved);
        const bool joined = made > 0u && sys_base__file__zzprivate_separator(resolved[made - 1u]);
        if (made + (joined ? 0u : 1u) + name_length >= SYS_BASE__FILE__PATH_MAX) return SYS__FILE__FAULT_WRITE;
        if (!joined) resolved[made] = '/';
        memcpy(resolved + made + (joined ? 0u : 1u), name, name_length + 1u);
    }
    return sys_base__file__zzprivate_inside(resolved) ? 0ull : SYS__FILE__FAULT_FENCED;
}

#endif /* SILVANN__PACKAGES_SYS_CPU_FILE_ROOTS_CUH */
