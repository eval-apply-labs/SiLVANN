#ifndef SILVANN__OPERATING_SYSTEMS_LINUX_OS_CUH
#define SILVANN__OPERATING_SYSTEMS_LINUX_OS_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* ══ LINUX'S ANSWERS TO `sys_os__*` — POSIX, AND LINUX'S OWN `/proc` AND `/sys` ══════════════════════════════════
 * Each call is the POSIX or Linux one it names, inline, so a caller moved onto the layer compiles to what it compiled
 * to before.
 * ▶ the contract: `packages/sys/contracts/abi/os.cuh`. */
typedef pthread_t       sys_os__thread;
typedef pthread_mutex_t sys_os__lock;
typedef pthread_cond_t  sys_os__condition;
typedef pthread_once_t  sys_os__once;
typedef pthread_key_t   sys_os__key;
typedef void*           sys_os__library;
typedef int             sys_os__file;
typedef cpu_set_t       sys_os__cpus;
#define SYS_OS__CPUS_MOST       CPU_SETSIZE
#define SYS_OS__LIBRARY_SUFFIX  ".so"
#define SYS_OS__NVIDIA_DRIVER   "libcuda.so.1"
#define SYS_OS__LOCK_INIT       PTHREAD_MUTEX_INITIALIZER
#define SYS_OS__CONDITION_INIT  PTHREAD_COND_INITIALIZER
#define SYS_OS__ONCE_INIT       PTHREAD_ONCE_INIT
#define SYS_OS__EXPORT          __attribute__((visibility("default")))

#include "../../packages/sys/contracts/abi/os.cuh"

static inline bool sys_os__thread__start(sys_os__thread* thread, sys_os__thread_body body, void* arg) {
    return pthread_create(thread, 0, body, arg) == 0;
}
static inline void sys_os__thread__join(sys_os__thread thread)   { (void)pthread_join(thread, 0); }
static inline void sys_os__thread__detach(sys_os__thread thread) { (void)pthread_detach(thread); }

static inline void sys_os__lock__init(sys_os__lock* lock) { (void)pthread_mutex_init(lock, 0); }
static inline void sys_os__lock__take(sys_os__lock* lock) { (void)pthread_mutex_lock(lock); }
static inline bool sys_os__lock__try(sys_os__lock* lock)  { return pthread_mutex_trylock(lock) == 0; }
static inline void sys_os__lock__give(sys_os__lock* lock) { (void)pthread_mutex_unlock(lock); }

static inline void sys_os__condition__init(sys_os__condition* condition) { (void)pthread_cond_init(condition, 0); }
static inline void sys_os__condition__wait(sys_os__condition* condition, sys_os__lock* lock) {
    (void)pthread_cond_wait(condition, lock);
}
/* ⛳ THE DEADLINE ON THE CONDITION'S OWN CLOCK, which is the system's wall clock for one made by the initializer. */
static inline void sys_os__condition__wait_for(sys_os__condition* condition, sys_os__lock* lock, uint64_t ns) {
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    const uint64_t at = (uint64_t)until.tv_nsec + ns;
    until.tv_sec += (time_t)(at / 1000000000ull);
    until.tv_nsec = (long)(at % 1000000000ull);
    (void)pthread_cond_timedwait(condition, lock, &until);
}
static inline void sys_os__condition__wake_one(sys_os__condition* condition) { (void)pthread_cond_signal(condition); }
static inline void sys_os__condition__wake_all(sys_os__condition* condition) { (void)pthread_cond_broadcast(condition); }

static inline void sys_os__once__run(sys_os__once* once, sys_os__once_body body) { (void)pthread_once(once, body); }

static inline bool sys_os__key__make(sys_os__key* key, sys_os__key_exit at_exit) { return pthread_key_create(key, at_exit) == 0; }
static inline void sys_os__key__set(sys_os__key key, void* value) { (void)pthread_setspecific(key, value); }

static inline sys_os__library sys_os__library__open(const char* path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static inline void* sys_os__library__find(sys_os__library library, const char* name) { return dlsym(library, name); }
static inline const char* sys_os__library__why(void) { return dlerror(); }
static inline const char* sys_os__library__path_of(const void* address) {
    Dl_info info;
    return dladdr(address, &info) == 0 ? 0 : info.dli_fname;
}
static inline bool sys_os__path__exists(const char* path) {
    struct stat st;
    return stat(path, &st) == 0;
}
static inline bool sys_os__path__is_directory(const char* path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}
static inline uintptr_t sys_os__library__base_of(const void* address) {
    Dl_info info;
    return dladdr(address, &info) ? (uintptr_t)info.dli_fbase : 0u;
}

static inline void sys_os__clock__read(struct timespec* now) { clock_gettime(CLOCK_MONOTONIC, now); }
static inline void sys_os__thread__sleep(const struct timespec* how_long) { nanosleep(how_long, 0); }
static inline void sys_os__thread__yield(void) { sched_yield(); }

/* ⛳ ALWAYS INLINE, the three of them: `MEASURED` 2026-10-18 (precision), left to GCC the engine module's package
 *   initialisation compiled differently once `file.cuh` called them — its own inlining weighed one call deeper — and
 *   forced, the module is the file it was before the layer, byte for byte. */
static inline __attribute__((always_inline)) sys_os__file sys_os__file__open(const char* path, bool direct) {
    return open(path, direct ? O_RDONLY | O_CLOEXEC | O_DIRECT : O_RDONLY | O_CLOEXEC);
}
static inline __attribute__((always_inline)) void sys_os__file__close(sys_os__file file) { (void)close(file); }
static inline __attribute__((always_inline)) int64_t sys_os__file__read_at(sys_os__file file, void* to, size_t bytes,
                                                                           uint64_t offset) {
    return pread(file, to, bytes, (off_t)offset);
}

static inline void* sys_os__memory__map(size_t bytes) {
    void* base = mmap(0, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return base == MAP_FAILED ? 0 : base;
}
static inline void sys_os__memory__unmap(void* base, size_t bytes) { (void)munmap(base, bytes); }
static inline bool sys_os__memory__guard(void* at, size_t bytes) { return mprotect(at, bytes, PROT_NONE) == 0; }
/* `mbind` by its number: the C library has no wrapper for it, and libnuma is not linked */
static inline bool sys_os__memory__interleave(void* base, size_t bytes, const unsigned long* nodes, unsigned long most) {
    return syscall(SYS_mbind, base, bytes, 3 /* MPOL_INTERLEAVE */, nodes, most, 0u) == 0;
}
static inline bool sys_os__memory__bind(void* base, size_t bytes, const unsigned long* nodes, unsigned long most) {
    return syscall(SYS_mbind, base, bytes, 2 /* MPOL_BIND */, nodes, most, 0u) == 0;
}
/* `errno` as the failed `mbind` left it: EPERM where a seccomp filter refuses the call (`MEASURED` in a vast.ai
 * container without CAP_SYS_NICE, measurements/2026-11-10_nn140_2xa40.md), ENOSYS where the kernel has no NUMA policy.
 * A node without the memory, or not one the process may use, is EINVAL or ENOMEM, and stays a failure. */
static inline bool sys_os__memory__policy_refused(void) { return errno == EPERM || errno == ENOSYS; }
/* `posix_memalign`, which glibc and Android's bionic both have (bionic's `aligned_alloc` begins at API 28) */
static inline void* sys_os__memory__aligned(size_t alignment, size_t bytes) {
    void* at = 0;
    return posix_memalign(&at, alignment, bytes) == 0 ? at : 0;
}
static inline void sys_os__memory__aligned_free(void* at) { free(at); }

static inline void sys_os__cpus__clear(sys_os__cpus* set) { CPU_ZERO(set); }
static inline void sys_os__cpus__add(sys_os__cpus* set, int cpu) { CPU_SET(cpu, set); }
static inline bool sys_os__cpus__has(const sys_os__cpus* set, int cpu) { return CPU_ISSET(cpu, set); }
static inline int  sys_os__cpus__count(const sys_os__cpus* set) { return CPU_COUNT(set); }
static inline bool sys_os__cpus__of_thread(sys_os__cpus* set) { return sched_getaffinity(0, sizeof *set, set) == 0; }
static inline bool sys_os__cpus__to_thread(const sys_os__cpus* set) { return sched_setaffinity(0, sizeof *set, set) == 0; }
/* Linux keeps an affinity a thread, and `sched_setaffinity(0, …)` sets the calling thread's — bionic has no
 * `pthread_setaffinity_np` */
static inline void sys_os__cpu__pin_thread(int cpu) {
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    (void)sched_setaffinity(0, sizeof set, &set);
}
static inline int sys_os__cpu__now(void) { return sched_getcpu(); }
/* ⛳ THE TOPOLOGY IS `/sys/devices/system/cpu`: a CPU's node is the `node<n>` link in its folder, its package and core
 *   two numbers in its `topology/`. A container without `/sys` answers -1 for each. */
static inline int sys_os__cpu__node(int cpu) {
    char path[128];
    for (int n = 0; n < 64; ++n) {
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/node%d", cpu, n);
        if (access(path, F_OK) == 0) return n;
    }
    return -1;
}
static inline int sys_os__zzprivate_read_int(const char* path) {
    FILE* f = fopen(path, "r"); int v = -1;
    if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); }
    return v;
}
static inline void sys_os__cpu__core(int cpu, int* package, int* core) {
    char path[128];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    *package = sys_os__zzprivate_read_int(path);
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
    *core = sys_os__zzprivate_read_int(path);
}
/* each CPU's line of `/proc/stat`: busy is user, nice, system, irq, softirq and steal; total adds idle and iowait */
static inline void sys_os__cpu__ticks(unsigned long long* busy, unsigned long long* total, int most) {
    FILE* f = fopen("/proc/stat", "r"); char line[512];
    if (!f) return;
    while (fgets(line, sizeof line, f)) {
        int cpu; unsigned long long u, n, s, idle, io, irq, sirq, steal;
        if (sscanf(line, "cpu%d %llu %llu %llu %llu %llu %llu %llu %llu", &cpu, &u, &n, &s, &idle, &io, &irq, &sirq, &steal) == 9
            && cpu >= 0 && cpu < most) {
            busy[cpu] = u + n + s + irq + sirq + steal; total[cpu] = busy[cpu] + idle + io;
        }
    }
    fclose(f);
}
/* A CPU's speed: the scheduler's `cpu__capacity` where the kernel keeps it (1024 the fastest CPU, each other in proportion —
 * an Arm processor's big and little cores), else its highest clock in kHz (`cpufreq/cpuinfo_max_freq`); -1 where
 * neither can be read. */
static inline int sys_os__cpu__capacity(int cpu) {
    char path[128];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
    const int capacity = sys_os__zzprivate_read_int(path);
    if (capacity > 0) return capacity;
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    const int khz = sys_os__zzprivate_read_int(path);
    return khz > 0 ? khz : -1;
}
static inline long sys_os__cpu__l2_bytes(void) { return sysconf(_SC_LEVEL2_CACHE_SIZE); }

/* Always inline, as the file's calls are: `MEASURED`, left to GCC the engine module's pybind setup compiled differently.
 * Spelled through a name, so a definition below reads as one. */
#define SYS_OS__ZZPRIVATE_ALWAYS __attribute__((always_inline))

/* ⛳ OPENCL'S LOADER, ASKED FOR ONE VENDOR'S GPUS (`pci_vendor`): each named by its OpenCL device name, as Windows'
 *   `cards__names` names every GPU's — an AMD card's is its `gfx`, Intel's its product — up to `most`, in the order the loader
 *   lists them. Loaded by name and left loaded for the family that opens next. The calls' types are OpenCL's, spelled
 *   here without its headers. */
static inline SYS_OS__ZZPRIVATE_ALWAYS uint32_t sys_os__zzprivate_opencl_gpus(char* names, uint32_t name_bytes, uint32_t most,
                                                                              uint32_t pci_vendor, bool discrete_only) {
    if (most == 0u) return 0u;
    typedef int32_t (*platforms_fn)(uint32_t, void**, uint32_t*);
    typedef int32_t (*devices_fn)(void*, uint64_t, uint32_t, void**, uint32_t*);
    typedef int32_t (*info_fn)(void*, uint32_t, size_t, void*, size_t*);
    void* cl = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (cl == 0) return 0u;
    const platforms_fn platforms = (platforms_fn)dlsym(cl, "clGetPlatformIDs");
    const devices_fn   devices   = (devices_fn)dlsym(cl, "clGetDeviceIDs");
    const info_fn      info      = (info_fn)dlsym(cl, "clGetDeviceInfo");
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
            /* 0x1001 is CL_DEVICE_VENDOR_ID, 0x102B CL_DEVICE_NAME */
            if (info(device[d], 0x1001u, sizeof vendor, &vendor, 0) != 0 || vendor != pci_vendor) continue;
            /* 0x1035 is CL_DEVICE_HOST_UNIFIED_MEMORY: an integrated GPU's memory is the host's */
            uint32_t unified = 1u;
            if (discrete_only && (info(device[d], 0x1035u, sizeof unified, &unified, 0) != 0 || unified != 0u)) continue;
            memset(name, 0, sizeof name);
            if (info(device[d], 0x102Bu, sizeof name - 1u, name, 0) != 0 || name[0] == 0) continue;
            char* to = names + (size_t)(n++) * name_bytes;
            strncpy(to, name, name_bytes - 1u);
            to[name_bytes - 1u] = 0;
        }
    }
    return n;
}

/* ⛳ A DISCRETE INTEL GPU (an Arc), BY OPENCL'S LOADER — asked only where the system shows a display device of Intel's off
 *   the processor's own bus (`/sys/class/drm/card<n>/device`, PCI vendor 0x8086 at a bus other than 00: an integrated GPU
 *   sits at 0000:00:02.0), read before any library is loaded, and only where no AMD card was named — OpenCL's loader starts
 *   every vendor's part it lists, and ROCm's beside an AMD card would be a second ROCm before its family opens (▶ the
 *   silicon families' `choose.cuh`). The loader then names Intel's devices whose memory is not the host's: an integrated
 *   GPU stays the experimental `SILVANN_IGPU_CPU`'s (▶ `cards__intel_names`). `MEASURED` an Arc Pro B70 (Battlemage, `xe`,
 *   compute runtime 26.22) on a rented box: named only with that switch before (measurements/2026-12-19_intel_arc_b70_rental.md). */
static inline SYS_OS__ZZPRIVATE_ALWAYS uint32_t sys_os__zzprivate_intel_discrete(char* names, uint32_t name_bytes, uint32_t most) {
    bool discrete = false;
    for (int card = 0; card < 16 && !discrete; ++card) {
        char path[64], link[256];
        snprintf(path, sizeof path, "/sys/class/drm/card%d/device/vendor", card);
        FILE* f = fopen(path, "r");
        if (f == 0) continue;
        unsigned int vendor = 0u;
        const bool intel = fscanf(f, "%x", &vendor) == 1 && vendor == 0x8086u;
        fclose(f);
        if (!intel) continue;
        snprintf(path, sizeof path, "/sys/class/drm/card%d/device", card);
        const ssize_t got = readlink(path, link, sizeof link - 1u);
        if (got <= 0) continue;
        link[got] = 0;
        const char* pci = strrchr(link, '/');
        pci = pci ? pci + 1 : link;                          /* domain:bus:device.function, e.g. 0000:03:00.0 */
        const char* bus = strchr(pci, ':');
        if (bus != 0 && strncmp(bus + 1, "00:", 3) != 0) discrete = true;
    }
    return discrete ? sys_os__zzprivate_opencl_gpus(names, name_bytes, most, 0x8086u, true) : 0u;
}

/* ⛳ THE KERNEL DRIVER'S TOPOLOGY, `/sys/class/kfd/kfd/topology/nodes/<n>/properties`: every GPU node carries
 *   `gfx_target_version` as a number, major·10000 + minor·100 + stepping, and its name is `gfx` then the major in decimal
 *   and the other two in hex — 90006 is `gfx906`, 90010 `gfx90a`, 110000 `gfx1100`. A CPU node carries 0 and is
 *   skipped. The nodes are read in numeric order, so the answer is the same on every read.
 * ⛳ WSL2 HAS NO KFD: its GPUs are `/dev/dxg`, behind Windows' driver, and the topology names none. There an AMD card is
 *   named as Windows names it, by OpenCL's loader (PCI vendor 0x1002) — ROCm's OpenCL inside WSL2, from the ROCm the AMD
 *   family then opens (`MEASURED` an RX 9070 XT on SaladCloud, ROCm 7.2: `gfx1201`,
 *   measurements/2026-11-10_amd_radeon_wave64.md). NVIDIA's cards are its driver's to name, there as here.
 * ⛳ QUALCOMM'S GPU IS ITS OWN KERNEL DRIVER'S, `kgsl`: `/sys/class/kgsl/kgsl-3d0/gpu_model` names it — `Adreno660v2` on
 *   the Razer Edge, read by an app's own user where the folder itself is not listed (`MEASURED` in Termux,
 *   measurements/2026-11-11_nn187_adreno_family_razer_edge.md). An Android phone's one GPU; no runtime is started to
 *   learn it. */
static inline __attribute__((always_inline)) uint32_t sys_os__cards__names(char* names, uint32_t name_bytes, uint32_t most) {
    uint32_t n = 0u;
    for (uint32_t node = 0u; node < 256u && n < most; ++node) {
        char path[96];
        snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%u/properties", node);
        FILE* f = fopen(path, "r");
        if (f == 0) break;               /* no kfd at all, or past the last node: they are numbered densely */
        char key[64];
        unsigned long long value = 0ull, version = 0ull;
        while (fscanf(f, "%63s %llu", key, &value) == 2)
            if (strcmp(key, "gfx_target_version") == 0) version = value;
        fclose(f);
        if (version == 0ull) continue;   /* a CPU node */
        snprintf(names + (size_t)(n++) * name_bytes, name_bytes, "gfx%llu%llx%llx",
                 version / 10000ull, (version / 100ull) % 100ull, version % 100ull);
    }
    if (n == 0u && access("/dev/dxg", F_OK) == 0) n = sys_os__zzprivate_opencl_gpus(names, name_bytes, most, 0x1002u, false);
    if (n == 0u) n = sys_os__zzprivate_intel_discrete(names, name_bytes, most);
    FILE* kgsl = n < most ? fopen("/sys/class/kgsl/kgsl-3d0/gpu_model", "r") : 0;
    if (kgsl != 0) {
        char model[64];
        if (fgets(model, sizeof model, kgsl) != 0) {
            model[strcspn(model, " \r\n")] = 0;
            if (model[0] != 0) snprintf(names + (size_t)(n++) * name_bytes, name_bytes, "%s", model);
        }
        fclose(kgsl);
    }
    return n;
}
/* ⛳ LINUX'S INTEL GPUS, BY OPENCL'S LOADER — the kernel's topology above is AMD's driver's alone. Asked only where the
 *   system shows a display device of Intel's (PCI vendor 0x8086, `/sys/class/drm/card<n>/device/vendor`), read before any
 *   library is loaded; then OpenCL's loader names Intel's devices (above). */
static inline __attribute__((always_inline)) uint32_t sys_os__cards__intel_names(char* names, uint32_t name_bytes, uint32_t most) {
    bool intel = false;
    for (int card = 0; card < 16 && !intel; ++card) {
        char path[64];
        snprintf(path, sizeof path, "/sys/class/drm/card%d/device/vendor", card);
        FILE* f = fopen(path, "r");
        if (f == 0) continue;
        unsigned int vendor = 0u;
        if (fscanf(f, "%x", &vendor) == 1 && vendor == 0x8086u) intel = true;
        fclose(f);
    }
    return intel ? sys_os__zzprivate_opencl_gpus(names, name_bytes, most, 0x8086u, false) : 0u;
}

#endif /* SILVANN__OPERATING_SYSTEMS_LINUX_OS_CUH */
