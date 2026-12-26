#ifndef SILVANN__OPERATING_SYSTEMS_WINDOWS_OS_CUH
#define SILVANN__OPERATING_SYSTEMS_WINDOWS_OS_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
/* Win32's headers spell plain words as macros — `near` and `far` empty, `IN`, `OUT` and `OPTIONAL` empty — which the
 * tree spells as names; they are those headers' alone, so they end here. */
#undef near
#undef far
#undef IN
#undef OUT
#undef OPTIONAL
#include <malloc.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ══ WINDOWS' ANSWERS TO `sys_os__*` — WIN32 THREADS, SLIM LOCKS, CONDITION VARIABLES ═════════════════════════════
 * `ASSUMED` until a Windows compiler has built it and the checks have run on a Windows PC (NN-94): written against
 * Win32's documentation, never compiled. Each type has a static initializer, as POSIX's has, so a lock or a condition
 * declared at file scope needs no call to make it. A slim lock is given by the thread that took it — the contract's
 * rule, and POSIX's for a default mutex.
 * ▶ the contract: `packages/sys/contracts/abi/os.cuh`. */
typedef HANDLE             sys_os__thread;
typedef SRWLOCK            sys_os__lock;
typedef CONDITION_VARIABLE sys_os__condition;
typedef INIT_ONCE          sys_os__once;
typedef DWORD              sys_os__key;
typedef void*              sys_os__library;
typedef int                sys_os__file;
#define SYS_OS__CPUS_MOST       1024
typedef struct sys_os__cpus { unsigned long long word[SYS_OS__CPUS_MOST / 64]; } sys_os__cpus;
#define SYS_OS__LIBRARY_SUFFIX  ".dll"
#define SYS_OS__NVIDIA_DRIVER   "nvcuda.dll"
#define SYS_OS__LOCK_INIT       SRWLOCK_INIT
#define SYS_OS__CONDITION_INIT  CONDITION_VARIABLE_INIT
#define SYS_OS__ONCE_INIT       INIT_ONCE_STATIC_INIT
#define SYS_OS__EXPORT          __declspec(dllexport)

#include "../../packages/sys/contracts/abi/os.cuh"

/* A Win32 thread runs `DWORD (WINAPI*)(LPVOID)`; the contract's body is `void* (*)(void*)`, so a thread starts on this
 * trampoline, which takes the body and its argument from the heap and frees them before running it. */
typedef struct sys_os__windows_start { sys_os__thread_body body; void* arg; } sys_os__windows_start;
static DWORD WINAPI sys_os__zzprivate_trampoline(LPVOID start) {
    const sys_os__windows_start s = *(const sys_os__windows_start*)start;
    free(start);
    (void)s.body(s.arg);
    return 0u;
}
static inline bool sys_os__thread__start(sys_os__thread* thread, sys_os__thread_body body, void* arg) {
    sys_os__windows_start* s = (sys_os__windows_start*)malloc(sizeof *s);
    if (s == 0) return false;
    s->body = body;
    s->arg = arg;
    const HANDLE h = CreateThread(0, 0, sys_os__zzprivate_trampoline, s, 0, 0);
    if (h == 0) { free(s); return false; }
    *thread = h;
    return true;
}
static inline void sys_os__thread__join(sys_os__thread thread)   { (void)WaitForSingleObject(thread, INFINITE); (void)CloseHandle(thread); }
static inline void sys_os__thread__detach(sys_os__thread thread) { (void)CloseHandle(thread); }

static inline void sys_os__lock__init(sys_os__lock* lock) { InitializeSRWLock(lock); }
static inline void sys_os__lock__take(sys_os__lock* lock) { AcquireSRWLockExclusive(lock); }
static inline bool sys_os__lock__try(sys_os__lock* lock)  { return TryAcquireSRWLockExclusive(lock) != 0; }
static inline void sys_os__lock__give(sys_os__lock* lock) { ReleaseSRWLockExclusive(lock); }

static inline void sys_os__condition__init(sys_os__condition* condition) { InitializeConditionVariable(condition); }
static inline void sys_os__condition__wait(sys_os__condition* condition, sys_os__lock* lock) {
    (void)SleepConditionVariableSRW(condition, lock, INFINITE, 0);
}
static inline void sys_os__condition__wait_for(sys_os__condition* condition, sys_os__lock* lock, uint64_t ns) {
    const uint64_t ms = (ns + 999999ull) / 1000000ull;            /* at least a millisecond: Win32 counts in them */
    (void)SleepConditionVariableSRW(condition, lock, (DWORD)(ms > 0xFFFFFFFEull ? 0xFFFFFFFEull : ms), 0);
}
static inline void sys_os__condition__wake_one(sys_os__condition* condition) { WakeConditionVariable(condition); }
static inline void sys_os__condition__wake_all(sys_os__condition* condition) { WakeAllConditionVariable(condition); }

/* `InitOnceExecuteOnce` calls `BOOL (CALLBACK*)(PINIT_ONCE, PVOID, PVOID*)`; the body rides in its parameter. */
static BOOL CALLBACK sys_os__zzprivate_once(PINIT_ONCE once, PVOID body, PVOID* context) {
    (void)once;
    (void)context;
    ((sys_os__once_body)body)();
    return TRUE;
}
static inline void sys_os__once__run(sys_os__once* once, sys_os__once_body body) {
    (void)InitOnceExecuteOnce(once, sys_os__zzprivate_once, (PVOID)body, 0);
}

/* A fiber-local slot, whose callback runs as a thread ends, as POSIX's key destructor does. On x64 one calling
 * convention serves both, so the contract's `at_exit` is the callback itself. */
static inline bool sys_os__key__make(sys_os__key* key, sys_os__key_exit at_exit) {
    const DWORD k = FlsAlloc((PFLS_CALLBACK_FUNCTION)at_exit);
    if (k == FLS_OUT_OF_INDEXES) return false;
    *key = k;
    return true;
}
static inline void sys_os__key__set(sys_os__key key, void* value) { (void)FlsSetValue(key, value); }

/* Win32 takes a path as UTF-16: the contract's UTF-8 becomes it here, and what Win32 answers becomes UTF-8 again, its
 * `\` turned to `/` so a caller's `rfind('/')` finds the folder. */
#define SYS_OS__WINDOWS_PATH 4096
static inline bool sys_os__windows_wide(const char* path, wchar_t* wide) {
    return path != 0 && MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, SYS_OS__WINDOWS_PATH) > 0;
}
static inline sys_os__library sys_os__library__open(const char* path) {
    wchar_t wide[SYS_OS__WINDOWS_PATH];
    if (!sys_os__windows_wide(path, wide)) return 0;
    for (wchar_t* c = wide; *c != L'\0'; ++c)   /* the altered search path takes its folder from `\` alone */
        if (*c == L'/') *c = L'\\';
    return (sys_os__library)LoadLibraryExW(wide, 0, LOAD_WITH_ALTERED_SEARCH_PATH);
}
static inline void* sys_os__library__find(sys_os__library library, const char* name) {
    return (void*)GetProcAddress((HMODULE)library, name);
}
static inline const char* sys_os__library__why(void) {
    static __declspec(thread) char why[512];
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, 0, GetLastError(), 0, why,
                                   (DWORD)sizeof why, 0);
    return n == 0u ? 0 : why;
}
static inline const char* sys_os__library__path_of(const void* address) {
    static __declspec(thread) char file[3u * SYS_OS__WINDOWS_PATH];
    HMODULE module = 0;
    wchar_t wide[SYS_OS__WINDOWS_PATH];
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)address, &module)) return 0;
    const DWORD n = GetModuleFileNameW(module, wide, SYS_OS__WINDOWS_PATH);
    if (n == 0u || n >= SYS_OS__WINDOWS_PATH) return 0;
    if (WideCharToMultiByte(CP_UTF8, 0, wide, -1, file, (int)sizeof file, 0, 0) <= 0) return 0;
    for (char* c = file; *c != 0; ++c) if (*c == '\\') *c = '/';
    return file;
}
static inline bool sys_os__path__exists(const char* path) {
    wchar_t wide[SYS_OS__WINDOWS_PATH];
    return sys_os__windows_wide(path, wide) && GetFileAttributesW(wide) != INVALID_FILE_ATTRIBUTES;
}
static inline bool sys_os__path__is_directory(const char* path) {
    wchar_t wide[SYS_OS__WINDOWS_PATH];
    if (!sys_os__windows_wide(path, wide)) return false;
    const DWORD a = GetFileAttributesW(wide);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) != 0u;
}
/* a link's own attributes: GetFileAttributesW does not follow a reparse point */
static inline bool sys_os__path__named(const char* path) {
    return sys_os__path__exists(path);
}
/* the file opened as itself — a folder too (FILE_FLAG_BACKUP_SEMANTICS) — and its final path asked of the handle, every
 * link and junction followed; the `\\?\` the system puts before it dropped, the answer UTF-8 */
static inline bool sys_os__path__resolve(const char* path, char* out, size_t out_bytes) {
    wchar_t wide[SYS_OS__WINDOWS_PATH], final_path[SYS_OS__WINDOWS_PATH];
    if (!sys_os__windows_wide(path, wide)) return false;
    const HANDLE h = CreateFileW(wide, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0, OPEN_EXISTING,
                                 FILE_FLAG_BACKUP_SEMANTICS, 0);
    if (h == INVALID_HANDLE_VALUE) return false;
    const DWORD n = GetFinalPathNameByHandleW(h, final_path, SYS_OS__WINDOWS_PATH, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    CloseHandle(h);
    if (n == 0u || n >= SYS_OS__WINDOWS_PATH) return false;
    const wchar_t* from = wcsncmp(final_path, L"\\\\?\\", 4) == 0 ? final_path + 4 : final_path;
    const int made = WideCharToMultiByte(CP_UTF8, 0, from, -1, out, (int)out_bytes, 0, 0);
    return made > 0;
}
/* a module's handle is the address it was loaded at */
static inline uintptr_t sys_os__library__base_of(const void* address) {
    HMODULE module = 0;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCWSTR)address, &module)) return 0u;
    return (uintptr_t)module;
}

/* The performance counter, which never steps back; a sleep in whole milliseconds, rounded up. */
static inline void sys_os__clock__read(struct timespec* now) {
    LARGE_INTEGER hz, count;
    (void)QueryPerformanceFrequency(&hz);
    (void)QueryPerformanceCounter(&count);
    now->tv_sec = (time_t)(count.QuadPart / hz.QuadPart);
    now->tv_nsec = (long)(count.QuadPart % hz.QuadPart * 1000000000ll / hz.QuadPart);
}
static inline void sys_os__thread__sleep(const struct timespec* how_long) {
    Sleep((DWORD)(how_long->tv_sec * 1000 + (how_long->tv_nsec + 999999L) / 1000000L));
}
static inline void sys_os__thread__yield(void) { (void)SwitchToThread(); }

/* ⛳ A FILE IS OPENED FOR OVERLAPPED READS, each read at its own offset and waited for, so several threads read one
 *   file at once as `pread` lets them; a handle opened without it has its reads taken one at a time. A handle fits an
 *   int: Windows keeps them within 32 bits, and one sign-extends back. */
static inline sys_os__file sys_os__file__open(const char* path, bool direct) {
    wchar_t wide[SYS_OS__WINDOWS_PATH];
    if (!sys_os__windows_wide(path, wide)) return -1;
    const DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | (direct ? FILE_FLAG_NO_BUFFERING : 0u);
    const HANDLE h = CreateFileW(wide, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0, OPEN_EXISTING,
                                 flags, 0);
    return h == INVALID_HANDLE_VALUE ? -1 : (sys_os__file)(intptr_t)h;
}
static inline void sys_os__file__close(sys_os__file file) { (void)CloseHandle((HANDLE)(intptr_t)file); }
static inline int64_t sys_os__file__read_at(sys_os__file file, void* to, size_t bytes, uint64_t offset) {
    OVERLAPPED at;
    memset(&at, 0, sizeof at);
    at.Offset = (DWORD)offset;
    at.OffsetHigh = (DWORD)(offset >> 32);
    at.hEvent = CreateEventW(0, TRUE, FALSE, 0);
    if (at.hEvent == 0) return -1;
    const HANDLE h = (HANDLE)(intptr_t)file;
    const DWORD ask = bytes > (1u << 30) ? (1u << 30) : (DWORD)bytes;   /* a short read: the caller asks for the rest */
    DWORD got = 0u;
    BOOL ok = ReadFile(h, to, ask, 0, &at);
    if (!ok && GetLastError() == ERROR_IO_PENDING) ok = TRUE;
    if (ok) ok = GetOverlappedResult(h, &at, &got, TRUE);
    const DWORD why = ok ? 0u : GetLastError();
    (void)CloseHandle(at.hEvent);
    if (!ok) return why == ERROR_HANDLE_EOF ? 0 : -1;
    return (int64_t)got;
}

static inline sys_os__file sys_os__file__create(const char* path) {
    wchar_t wide[SYS_OS__WINDOWS_PATH];
    if (!sys_os__windows_wide(path, wide)) return -1;
    const HANDLE h = CreateFileW(wide, GENERIC_WRITE, 0, 0, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, 0);
    return h == INVALID_HANDLE_VALUE ? -1 : (sys_os__file)(intptr_t)h;
}
/* A file opened without FILE_FLAG_OVERLAPPED writes synchronously at the offset its OVERLAPPED names */
static inline int64_t sys_os__file__write_at(sys_os__file file, const void* from, size_t bytes, uint64_t offset) {
    OVERLAPPED at;
    memset(&at, 0, sizeof at);
    at.Offset = (DWORD)offset;
    at.OffsetHigh = (DWORD)(offset >> 32);
    const DWORD ask = bytes > (1u << 30) ? (1u << 30) : (DWORD)bytes;   /* a short write: the caller writes the rest */
    DWORD wrote = 0u;
    return WriteFile((HANDLE)(intptr_t)file, from, ask, &wrote, &at) ? (int64_t)wrote : -1;
}

/* ⛳ MAPPED MEMORY IS COMMITTED: Windows has no pages without a reservation behind them, so a map larger than memory
 *   and the page file is refused here where Linux would map it. One system node: no interleave, no binding. */
static inline void* sys_os__memory__map(size_t bytes) { return VirtualAlloc(0, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); }
static inline void sys_os__memory__unmap(void* base, size_t bytes) { (void)bytes; (void)VirtualFree(base, 0, MEM_RELEASE); }
static inline bool sys_os__memory__guard(void* at, size_t bytes) {
    DWORD was = 0u;
    return VirtualProtect(at, bytes, PAGE_NOACCESS, &was) != 0;
}
static inline bool sys_os__memory__interleave(void* base, size_t bytes, const unsigned long* nodes, unsigned long most) {
    (void)base; (void)bytes; (void)nodes; (void)most;
    return false;
}
static inline bool sys_os__memory__bind(void* base, size_t bytes, const unsigned long* nodes, unsigned long most) {
    (void)base; (void)bytes; (void)nodes; (void)most;
    return false;
}
/* No policy call is made, so a false from either of the two above is always the system's own: it places no page by node */
static inline bool sys_os__memory__policy_refused(void) { return true; }
static inline void* sys_os__memory__aligned(size_t alignment, size_t bytes) { return _aligned_malloc(bytes, alignment); }
static inline void sys_os__memory__aligned_free(void* at) { _aligned_free(at); }

static inline size_t sys_os__memory__page_bytes(void) {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return (size_t)info.dwPageSize;
}
/* `MEM_RESERVE` alone: address space, nothing charged against the commit limit until `commit` */
static inline void* sys_os__memory__reserve(size_t bytes) { return VirtualAlloc(0, bytes, MEM_RESERVE, PAGE_NOACCESS); }
static inline void sys_os__memory__release(void* base, size_t bytes) { (void)bytes; (void)VirtualFree(base, 0, MEM_RELEASE); }
/* ⛳ `MEM_COMMIT` IS WHERE WINDOWS REFUSES: the pages are charged against the commit limit (the RAM and the page files) at
 *   once, so a shortage is a false here, and `populate` has nothing left to refuse. */
static inline bool sys_os__memory__commit(void* at, size_t bytes) { return VirtualAlloc(at, bytes, MEM_COMMIT, PAGE_READWRITE) != 0; }
static inline bool sys_os__memory__populate(void* at, size_t bytes) { (void)at; (void)bytes; return true; }
/* Large pages are asked for at the reservation on Windows, and only with a privilege a process rarely has: none here */
static inline bool sys_os__memory__huge_pages(void* at, size_t bytes) { (void)at; (void)bytes; return false; }
/* ⛳ BOUNDED BY THE WORKING SET: a lock past the process's minimum working set is refused (ERROR_WORKING_SET_QUOTA) */
static inline bool sys_os__memory__lock(void* at, size_t bytes) { return VirtualLock(at, bytes) != 0; }
static inline void sys_os__memory__unlock(void* at, size_t bytes) { (void)VirtualUnlock(at, bytes); }
static inline int64_t sys_os__file__size(sys_os__file file) {
    LARGE_INTEGER size;
    return GetFileSizeEx((HANDLE)(intptr_t)file, &size) ? (int64_t)size.QuadPart : -1;
}
static inline size_t sys_os__file__map_granularity(void) {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return (size_t)info.dwAllocationGranularity;
}
/* ⛳ NO GUARD ON WINDOWS: a view lands where the system places it, and laying one over a reservation needs the placeholder
 *   calls of Windows 10 1803 (`MapViewOfFile3`), which the oldest systems this tree builds for lack. `guard` is accepted
 *   and nothing is set aside for it. The mapping's handle is let go at once: the view holds what it needs. */
static inline void* sys_os__file__map(sys_os__file file, uint64_t offset, size_t bytes, size_t guard) {
    (void)guard;
    const HANDLE mapping = CreateFileMappingW((HANDLE)(intptr_t)file, 0, PAGE_WRITECOPY, 0u, 0u, 0);
    if (mapping == 0) return 0;
    void* view = MapViewOfFile(mapping, FILE_MAP_COPY, (DWORD)(offset >> 32), (DWORD)offset, bytes);
    (void)CloseHandle(mapping);
    return view;
}
static inline void sys_os__file__unmap(void* at, size_t bytes, size_t guard) { (void)bytes; (void)guard; (void)UnmapViewOfFile(at); }

/* ⛳ A CPU'S NUMBER IS ITS GROUP'S TIMES 64 PLUS ITS PLACE IN THE GROUP: Windows counts processors in groups of up to
 *   64, and a thread runs within one group. A set handed to a thread is its lowest group's part. */
static inline void sys_os__cpus__clear(sys_os__cpus* set) { memset(set, 0, sizeof *set); }
static inline void sys_os__cpus__add(sys_os__cpus* set, int cpu) {
    if (cpu >= 0 && cpu < SYS_OS__CPUS_MOST) set->word[cpu / 64] |= 1ull << (cpu % 64);
}
static inline bool sys_os__cpus__has(const sys_os__cpus* set, int cpu) {
    return cpu >= 0 && cpu < SYS_OS__CPUS_MOST && ((set->word[cpu / 64] >> (cpu % 64)) & 1ull) != 0ull;
}
static inline int sys_os__cpus__count(const sys_os__cpus* set) {
    int n = 0;
    for (int w = 0; w < SYS_OS__CPUS_MOST / 64; ++w)
        for (unsigned long long b = set->word[w]; b != 0ull; b &= b - 1ull) ++n;
    return n;
}
static inline bool sys_os__cpus__of_thread(sys_os__cpus* set) {
    GROUP_AFFINITY g;
    memset(&g, 0, sizeof g);
    if (!GetThreadGroupAffinity(GetCurrentThread(), &g) || g.Group >= SYS_OS__CPUS_MOST / 64) return false;
    sys_os__cpus__clear(set);
    set->word[g.Group] = (unsigned long long)g.Mask;
    return true;
}
static inline bool sys_os__cpus__to_thread(const sys_os__cpus* set) {
    for (int w = 0; w < SYS_OS__CPUS_MOST / 64; ++w) {
        if (set->word[w] == 0ull) continue;
        GROUP_AFFINITY g;
        memset(&g, 0, sizeof g);
        g.Group = (WORD)w;
        g.Mask = (KAFFINITY)set->word[w];
        return SetThreadGroupAffinity(GetCurrentThread(), &g, 0) != 0;
    }
    return false;
}
static inline void sys_os__cpu__pin_thread(int cpu) {
    GROUP_AFFINITY g;
    memset(&g, 0, sizeof g);
    g.Group = (WORD)(cpu / 64);
    g.Mask = (KAFFINITY)1 << (cpu % 64);
    (void)SetThreadGroupAffinity(GetCurrentThread(), &g, 0);
}
static inline int sys_os__cpu__now(void) {
    PROCESSOR_NUMBER p;
    GetCurrentProcessorNumberEx(&p);
    return (int)p.Group * 64 + (int)p.Number;
}
static inline int sys_os__cpu__node(int cpu) { (void)cpu; return -1; }
/* The processors' relations, read whole: a core's and a package's CPUs as group masks, a cache's level and size. The
 * caller frees what it answers. */
static inline char* sys_os__windows_relations(LOGICAL_PROCESSOR_RELATIONSHIP which, DWORD* bytes) {
    *bytes = 0u;
    (void)GetLogicalProcessorInformationEx(which, 0, bytes);
    char* info = *bytes == 0u ? 0 : (char*)malloc(*bytes);
    if (info != 0 && !GetLogicalProcessorInformationEx(which, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)info, bytes)) {
        free(info);
        info = 0;
    }
    return info;
}
static inline void sys_os__cpu__core(int cpu, int* package, int* core) {
    *package = -1;
    *core = -1;
    DWORD bytes = 0u;
    char* info = sys_os__windows_relations(RelationAll, &bytes);
    if (info == 0) return;
    int cores = 0, packages = 0;
    for (DWORD at = 0u; at < bytes; ) {
        const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(info + at);
        if (e->Relationship == RelationProcessorCore || e->Relationship == RelationProcessorPackage) {
            const bool is_core = e->Relationship == RelationProcessorCore;
            for (WORD g = 0u; g < e->Processor.GroupCount; ++g) {
                const GROUP_AFFINITY* a = &e->Processor.GroupMask[g];
                if (cpu / 64 == (int)a->Group && ((a->Mask >> (cpu % 64)) & 1u) != 0u) {
                    if (is_core) *core = cores; else *package = packages;
                }
            }
            if (is_core) ++cores; else ++packages;
        }
        at += e->Size;
    }
    free(info);
}
/* Not read here: every CPU counts as idle, so every core is offered. */
static inline void sys_os__cpu__ticks(unsigned long long* busy, unsigned long long* total, int most) {
    (void)busy; (void)total; (void)most;
}
/* Not read here: every CPU counts as fast as the others. */
static inline int sys_os__cpu__capacity(int cpu) { (void)cpu; return -1; }
static inline long sys_os__cpu__l2_bytes(void) {
    DWORD bytes = 0u;
    char* info = sys_os__windows_relations(RelationCache, &bytes);
    long l2 = 0;
    for (DWORD at = 0u; info != 0 && at < bytes && l2 == 0; ) {
        const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(info + at);
        if (e->Relationship == RelationCache && e->Cache.Level == 2u) l2 = (long)e->Cache.CacheSize;
        at += e->Size;
    }
    free(info);
    return l2;
}
/* ⛳ Not read here: a job object's hard cap on its CPU rate (`JobObjectCpuRateControlInformation`) would be Windows' limit,
 *   and no machine this family is tested on sets one, so nothing counts as limiting the process. */
static inline int sys_os__cpus__quota(void) { return 0; }

/* ⛳ OPENCL'S LOADER NAMES THE GPUS: every vendor's driver installs `OpenCL.dll` and its own part behind it, and a card
 *   is named by its OpenCL device name, the name the OpenCL families look for — an AMD card's is its `gfx`. NVIDIA's
 *   are left to its driver, which names them by compute capability. Loaded by name, so nothing links against it, and
 *   left loaded for the family that opens next. The calls' types are OpenCL's, spelled here without its headers. */
static inline uint32_t sys_os__cards__names(char* names, uint32_t name_bytes, uint32_t most) {
    typedef int32_t (*platforms_fn)(uint32_t, void**, uint32_t*);
    typedef int32_t (*devices_fn)(void*, uint64_t, uint32_t, void**, uint32_t*);
    typedef int32_t (*info_fn)(void*, uint32_t, size_t, void*, size_t*);
    const HMODULE cl = LoadLibraryExW(L"OpenCL.dll", 0, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (cl == 0) return 0u;
    const platforms_fn platforms = (platforms_fn)GetProcAddress(cl, "clGetPlatformIDs");
    const devices_fn   devices   = (devices_fn)GetProcAddress(cl, "clGetDeviceIDs");
    const info_fn      info      = (info_fn)GetProcAddress(cl, "clGetDeviceInfo");
    void* platform[16];
    uint32_t platform_count = 0u, n = 0u;
    if (platforms == 0 || devices == 0 || info == 0 || platforms(16u, platform, &platform_count) != 0) return 0u;
    for (uint32_t p = 0u; p < platform_count && p < 16u && n < most; ++p) {
        void* device[16];
        uint32_t device_count = 0u;
        /* (1 << 2) is CL_DEVICE_TYPE_GPU */
        if (devices(platform[p], 1ull << 2, 16u, device, &device_count) != 0) continue;
        for (uint32_t d = 0u; d < device_count && d < 16u && n < most; ++d) {
            uint32_t vendor = 0u;
            char name[256];
            /* 0x1001 is CL_DEVICE_VENDOR_ID, 0x102B CL_DEVICE_NAME; 0x10DE is NVIDIA's PCI vendor */
            if (info(device[d], 0x1001u, sizeof vendor, &vendor, 0) != 0 || vendor == 0x10DEu) continue;
            memset(name, 0, sizeof name);
            if (info(device[d], 0x102Bu, sizeof name - 1u, name, 0) != 0 || name[0] == 0) continue;
            char* to = names + (size_t)(n++) * name_bytes;
            strncpy(to, name, name_bytes - 1u);
            to[name_bytes - 1u] = 0;
        }
    }
    return n;
}
/* Intel's GPUs are among those OpenCL's loader names to `cards__names` above. */
static inline uint32_t sys_os__cards__intel_names(char* names, uint32_t name_bytes, uint32_t most) {
    (void)names; (void)name_bytes; (void)most;
    return 0u;
}

#endif /* SILVANN__OPERATING_SYSTEMS_WINDOWS_OS_CUH */
