#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_ABI_OS_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_ABI_OS_CUH

/* ══ ⭐⭐⭐ WHAT THE TREE ASKS OF AN OPERATING SYSTEM — ONE CONTRACT, A FOLDER A SYSTEM ANSWERING IT ═══════════════════
 *
 * ⚖ 2026-10-18, the architect: *"we can do an os layer so that in the same way of silicon wrapper calls get routed to
 * the correct methods for the system"*. As a silicon family answers nn's doors with its own kernels, a system answers
 * these calls with its own: `operating_systems/linux/os.cuh` and `operating_systems/windows/os.cuh`, the one for the
 * system being built chosen by `operating_systems/os.cuh`. The engine, the packages and the families call `sys_os__*`,
 * never pthread, `dlopen` or `mmap` by name.
 * ⛳ CHOSEN WHEN THE TREE IS BUILT, NOT WHEN IT RUNS: a binary is built for one system, so the calls are the system's
 *   own, inline — the expert loader's locks and the runners' conditions cost what they cost before the layer.
 * ⛳ A SYSTEM'S FILE DEFINES THE TYPES AND THEIR STATIC INITIALIZERS, INCLUDES THIS FILE, THEN ANSWERS EVERY CALL. A
 *   call it leaves unanswered is a declaration with no body, which the compiler reports where it is used.
 * ⛳ AND HOW A LIBRARY OFFERS A FUNCTION BY NAME: `SYS_OS__EXPORT` before it — a family's entry point, the C calls a
 *   host finds in the engine's module by name.
 *   ▶ `docs/design/windows_native.md`. */

/* ── threads ─────────────────────────────────────────────────────────────────────────────────────────────────────
 *   sys_os__thread      a running thread, joined or let go exactly once
 *   A thread runs `body(arg)`; its result is not kept. */
typedef void* (*sys_os__thread_body)(void* arg);
static inline bool sys_os__thread__start(sys_os__thread* thread, sys_os__thread_body body, void* arg);
static inline void sys_os__thread__join(sys_os__thread thread);
static inline void sys_os__thread__detach(sys_os__thread thread);

/* ── locks and conditions ────────────────────────────────────────────────────────────────────────────────────────
 *   sys_os__lock        SYS_OS__LOCK_INIT        taken and given by one thread, never twice by it
 *   sys_os__condition   SYS_OS__CONDITION_INIT   waited on with its lock taken; a wait may end with no wake, and
 *                                                `wait_for` ends after `ns` nanoseconds at the latest */
static inline void sys_os__lock__init(sys_os__lock* lock);
static inline void sys_os__lock__take(sys_os__lock* lock);
static inline bool sys_os__lock__try(sys_os__lock* lock);
static inline void sys_os__lock__give(sys_os__lock* lock);
static inline void sys_os__condition__init(sys_os__condition* condition);
static inline void sys_os__condition__wait(sys_os__condition* condition, sys_os__lock* lock);
static inline void sys_os__condition__wait_for(sys_os__condition* condition, sys_os__lock* lock, uint64_t ns);
static inline void sys_os__condition__wake_one(sys_os__condition* condition);
static inline void sys_os__condition__wake_all(sys_os__condition* condition);

/* ── once ────────────────────────────────────────────────────────────────────────────────────────────────────────
 *   sys_os__once        SYS_OS__ONCE_INIT        `body` runs the first time any thread asks; the others wait for it */
typedef void (*sys_os__once_body)(void);
static inline void sys_os__once__run(sys_os__once* once, sys_os__once_body body);

/* ── a thread's key ──────────────────────────────────────────────────────────────────────────────────────────────
 *   sys_os__key         a word each thread holds of its own; `at_exit(value)` runs as a thread that set one ends */
typedef void (*sys_os__key_exit)(void* value);
static inline bool sys_os__key__make(sys_os__key* key, sys_os__key_exit at_exit);
static inline void sys_os__key__set(sys_os__key key, void* value);

/* ── libraries, and paths ────────────────────────────────────────────────────────────────────────────────────────
 *   sys_os__library     a library loaded into the process, 0 when it would not load
 *   SYS_OS__LIBRARY_SUFFIX  a library's file ending on this system; SYS_OS__NVIDIA_DRIVER  the NVIDIA driver's library
 *   A path is UTF-8, its separator `/` (Windows takes it too). `library__why` is the last refusal in words, or 0;
 *   `library__path_of` the file of the library an address is in, or 0 — the string the system's, kept until the next
 *   call on this thread. */
static inline sys_os__library sys_os__library__open(const char* path);
static inline void* sys_os__library__find(sys_os__library library, const char* name);
static inline const char* sys_os__library__why(void);
static inline const char* sys_os__library__path_of(const void* address);
static inline bool sys_os__path__exists(const char* path);
static inline bool sys_os__path__is_directory(const char* path);
/*   `path__named` whether the path names anything, a link that leads nowhere included (its last part not followed);
 *   `path__resolve` the path an existing file or folder is at, absolute, every `.`, `..` and link followed, into `out`
 *   of `out_bytes` with its end: false where the path names nothing there or `out` is too short. */
static inline bool sys_os__path__named(const char* path);
static inline bool sys_os__path__resolve(const char* path, char* out, size_t out_bytes);
/*   `library__base_of` the address the library an address is in was loaded at, or 0. */
static inline uintptr_t sys_os__library__base_of(const void* address);

/* ── the clock, a sleep, a yield ─────────────────────────────────────────────────────────────────────────────────
 *   A time is C's `struct timespec`. `clock__read` reads a clock that never steps back, from a zero of the system's own;
 *   `thread__sleep` gives the processor up for at least `how_long`; `thread__yield` lets another thread run first. */
static inline void sys_os__clock__read(struct timespec* now);
static inline void sys_os__thread__sleep(const struct timespec* how_long);
static inline void sys_os__thread__yield(void);

/* ── files ───────────────────────────────────────────────────────────────────────────────────────────────────────
 *   sys_os__file        a file open for reading: an int, never negative — a descriptor, or a handle, which Windows
 *                       keeps within 32 bits — and negative when it would not open
 *   `direct` asks that reads skip the system's cache; each read is then whole pages, at a whole page, into memory on a
 *   whole page. A system or a file system that will not refuses that open, and the file still opens without it.
 *   `read_at` answers the bytes it read, fewer than asked at the end of the file; 0 or less, none. */
static inline sys_os__file sys_os__file__open(const char* path, bool direct);
static inline void sys_os__file__close(sys_os__file file);
static inline int64_t sys_os__file__read_at(sys_os__file file, void* to, size_t bytes, uint64_t offset);
/*   `file__create`        a file opened for writing, made where there is none and emptied where there is, or -1;
 *                        `file__write_at` `bytes` from `from` into it at `offset`: the bytes written, or -1 */
static inline sys_os__file sys_os__file__create(const char* path);
static inline int64_t sys_os__file__write_at(sys_os__file file, const void* from, size_t bytes, uint64_t offset);

/* ── memory ──────────────────────────────────────────────────────────────────────────────────────────────────────
 *   `memory__map`         `bytes` of zeroed pages to read and write with nothing set aside behind them — a range larger
 *                        than the machine maps, and fails only where it is touched — or 0; `memory__unmap` gives back
 *                        what one map took, whole
 *   `memory__guard`       those pages untouchable: a touch is a fault
 *   `memory__interleave` / `memory__bind`  a map's pages from the nodes in `nodes` (a bit a node, `most` bits) in turn,
 *                        or from those alone
 *   `memory__policy_refused`  on the thread whose `memory__interleave` or `memory__bind` just answered false, asked
 *                        before any other call: whether the system refused the call itself — it places no page by
 *                        node here (a container's seccomp filter, a kernel without NUMA), and each page is on the node
 *                        of the thread that first touches it — rather than the nodes asked for lacking the memory
 *   `memory__aligned`     `bytes` of the heap at a multiple of `alignment`, or 0, given back by `memory__aligned_free`
 *                        and by nothing else */
static inline void* sys_os__memory__map(size_t bytes);
static inline void sys_os__memory__unmap(void* base, size_t bytes);
static inline bool sys_os__memory__guard(void* at, size_t bytes);
static inline bool sys_os__memory__interleave(void* base, size_t bytes, const unsigned long* nodes, unsigned long most);
static inline bool sys_os__memory__bind(void* base, size_t bytes, const unsigned long* nodes, unsigned long most);
static inline bool sys_os__memory__policy_refused(void);
static inline void* sys_os__memory__aligned(size_t alignment, size_t bytes);
static inline void sys_os__memory__aligned_free(void* at);

/* ── a region's memory: reserved, then committed ─────────────────────────────────────────────────────────────────
 * A region (▶ `contracts/objects/memory.cuh`) takes its address space first and its memory second, so a shortage is
 * refused where it is asked for rather than met by the system's out-of-memory killer later.
 *   `memory__page_bytes`  the system's page
 *   `memory__reserve`     `bytes` of address space and nothing behind it, every page untouchable, or 0; given back
 *                        whole by `memory__release`
 *   `memory__commit`      reserved pages made readable and writable, the system's memory set aside for them — false
 *                        where it would not; `memory__populate` every committed page backed now — false where the
 *                        system has not the memory. Placement (`memory__bind`, `interleave`) and `memory__huge_pages`
 *                        come between the two, before a page is touched
 *   `memory__huge_pages`  the pages asked to come as the system's huge pages where it has them (a hint: false where it
 *                        has none, which costs nothing)
 *   `memory__lock` / `memory__unlock`  the pages held in RAM, never paged out — false where the system's limit on what a
 *                        process may hold (RLIMIT_MEMLOCK, a working set's) refuses it
 *   `file__size`          the file's bytes, or -1
 *   `file__map_granularity`  what a file map's offset is a multiple of: the page on Linux, the allocation granularity
 *                        (64 KiB) on Windows
 *   `file__map`           `bytes` of the file from `offset` (a multiple of the granularity) as memory, copy-on-write — a
 *                        write lands in this process's own copy of the page and never in the file — with `guard` bytes
 *                        of untouchable pages each side where the system can place them, or 0; `file__unmap` gives back
 *                        what one map took */
static inline size_t sys_os__memory__page_bytes(void);
static inline void* sys_os__memory__reserve(size_t bytes);
static inline void sys_os__memory__release(void* base, size_t bytes);
static inline bool sys_os__memory__commit(void* at, size_t bytes);
static inline bool sys_os__memory__populate(void* at, size_t bytes);
static inline bool sys_os__memory__huge_pages(void* at, size_t bytes);
static inline bool sys_os__memory__lock(void* at, size_t bytes);
static inline void sys_os__memory__unlock(void* at, size_t bytes);
static inline int64_t sys_os__file__size(sys_os__file file);
static inline size_t sys_os__file__map_granularity(void);
static inline void* sys_os__file__map(sys_os__file file, uint64_t offset, size_t bytes, size_t guard);
static inline void sys_os__file__unmap(void* at, size_t bytes, size_t guard);

/* ── the processors ──────────────────────────────────────────────────────────────────────────────────────────────
 *   sys_os__cpus        a set of CPUs, each a number below SYS_OS__CPUS_MOST
 *   `cpus__of_thread` / `cpus__to_thread` the CPUs the calling thread may run on; `cpu__pin_thread` it on one alone;
 *   `cpu__now` the CPU it is on, or -1. A CPU's NUMA node, -1 when the system will not say; its package and its
 *   physical core, -1 each when it will not say; every CPU's busy and total ticks so far, by number below `most`, left
 *   as they were when it will not say; a CPU's speed beside the others' (`cpu__capacity`) — the system's own measure where
 *   it keeps one, else the CPU's highest clock — -1 when it will not say; the L2 cache's bytes, 0 or less when it will
 *   not say; the CPUs' worth of time the process may use (`cpus__quota`) — a container's or a service's limit, rounded down
 *   and at least one — 0 when nothing limits it or the system will not say. */
static inline void sys_os__cpus__clear(sys_os__cpus* set);
static inline void sys_os__cpus__add(sys_os__cpus* set, int cpu);
static inline bool sys_os__cpus__has(const sys_os__cpus* set, int cpu);
static inline int  sys_os__cpus__count(const sys_os__cpus* set);
static inline bool sys_os__cpus__of_thread(sys_os__cpus* set);
static inline bool sys_os__cpus__to_thread(const sys_os__cpus* set);
static inline void sys_os__cpu__pin_thread(int cpu);
static inline int  sys_os__cpu__now(void);
static inline int  sys_os__cpu__node(int cpu);
static inline void sys_os__cpu__core(int cpu, int* package, int* core);
static inline void sys_os__cpu__ticks(unsigned long long* busy, unsigned long long* total, int most);
static inline int  sys_os__cpu__capacity(int cpu);
static inline long sys_os__cpu__l2_bytes(void);
static inline int  sys_os__cpus__quota(void);

/* ── the cards the system names ──────────────────────────────────────────────────────────────────────────────────
 *   `cards__names` writes each GPU's name the system itself can give, as the families include cards, `name_bytes` a name, up
 *   to `most`, and answers how many: Linux's from the AMD kernel driver's topology (`gfx906`), or inside WSL2, which has
 *   none, AMD's GPUs by OpenCL's loader; Windows' from OpenCL's loader, every GPU but NVIDIA's (which its own driver
 *   names) by its OpenCL device name — an AMD card's is its `gfx`.
 *   In the order the system lists them, the same on every call. */
static inline uint32_t sys_os__cards__names(char* names, uint32_t name_bytes, uint32_t most);
/*   `cards__intel_names` the same for Intel's GPUs where `cards__names` does not name them — Linux's, by OpenCL's loader, asked only where
 *   the system shows a display device of Intel's — and none where it does (Windows'). */
static inline uint32_t sys_os__cards__intel_names(char* names, uint32_t name_bytes, uint32_t most);

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_ABI_OS_CUH */
