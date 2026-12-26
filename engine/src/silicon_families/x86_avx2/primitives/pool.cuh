#ifndef SILVANN__SILICON_FAMILIES_X86_AVX2_PRIMITIVES_POOL_CUH
#define SILVANN__SILICON_FAMILIES_X86_AVX2_PRIMITIVES_POOL_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../../../operating_systems/os.cuh"   /* threads, locks, the clock and the processors: the system's */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

/* ══ ⭐⭐ THE POOL — ONE THREAD A FREE CORE, AND A LAUNCH IS THEIR BLOCKS ══════════════════════════════
 * A launch of `blocks` blocks is those blocks spread over the pool's threads and the caller's own: each
 * takes the next block number, runs it, and takes another, and the launch returns when every block is
 * done. So the doors are synchronous here — there is no queue to wait on, and `sys__device__completed` has
 * nothing left to do.
 *
 * ⚖ *"your setup imagines the cpus threads as available, on a consumer pc it might not be the case… if we
 * start thrashing on the scheduler it might even make things slower"*. `MEASURED`
 * (`measurements/2026-09-27_avx2_expert_gemv.md`): with 28 of 56 logical CPUs busy, taking all 56 cost 3x
 * against taking the 28 free ones, because a layer ends at a barrier and one preempted thread stalls all
 * of them. So the pool is sized to what is FREE, once, when the family binds its device:
 *     allowed   the CPUs this process may run on (`sys_os__cpus__of_thread` — `taskset`, a cgroup's cpuset)
 *     cores     one per physical core among them, a sibling hyperthread never counted twice
 *     free      a core whose every CPU was idle more than half of a 50 ms sample of its ticks (`/proc/stat`)
 *     minus     one: the caller's own core — it runs blocks too, and it is the evaluator's runner
 *     capped    by `SILVANN_CPU_THREADS` when it is set above zero
 * and the threads are pinned one to a core, alternating sockets so a small pool still spans both.
 * ⛳ NOT YET: shrinking while running. Every launch ends at the same point, so the pool could time each
 *   thread and drop a core whose thread keeps finishing last; `REASONED`, not built.
 *
 * ══ ⭐⭐ A POOL A DEVICE, AND A SOCKET IS A DEVICE ══════════════════════════════════════════════════════
 * ⚖ *"once we implement the tensor parallelism primitives we can treat them as two independent workers and
 * that should increase the bandwith as it stops choking on NUMA"* · *"one driving thread per cpu"*.
 *     device 0      the whole machine, as it always was: every free core, on every socket
 *     device 1 + s  NUMA node s alone (the s-th that has a CPU this process may use): a thread on every free
 *                   core of it, and its memory on that node (`sys.cuh`)
 * Each device has its own pool, stood up the first time a thread binds it, and a thread launches on the
 * pool of the device IT has bound — so two workers on two sockets run two launches at once, each on its
 * own cores and its own memory.
 * ⛔⛔ ON A NODE THE CALLER RUNS NO BLOCKS AND IS NEVER MOVED — it hands the launch out and waits. `MEASURED`
 * against the first design, which pinned the binding thread to a core of the node: a copy from a
 *   CPU worker binds that worker's device on whatever thread runs it, so a card's driving thread was moved onto
 *   the node too, beside spinning pool threads — a card's steps of a 35B token went 20 -> 42 ms, and with a
 *   second thread left pinned on the same core a token took 7.9 s. A thread is where the scheduler puts it.
 * ⛔ Device 0 and a socket device overlap: a machine that chooses both puts two pools on the same cores. */

#define X86_AVX2__THREADS_MAX 256u
#define X86_AVX2__DEVICES_MAX 9u                  /* the whole machine, and up to eight nodes */

/* ══ ⭐⭐ A LAUNCH'S BLOCKS ARE SHARED OUT BY GROUP, EACH GROUP'S COUNTERS ON A LINE OF ITS OWN (NN-323) ══════════════════
 * A group is up to X86_AVX2__GROUP_CORES neighbouring cores of one package: its cores in the package's CPU order, cut
 *   in runs of eight. A launch gives each group a contiguous share of its blocks, in proportion to the group's seats (its
 *   threads, and the caller where the caller sits); a group's threads claim runs of its share from the group's own line,
 *   count them done there, and once it is spent take what is left of the other groups' shares. The caller waits for every
 *   group's count. The job — the body, its argument, the blocks and the generation that wakes the threads — is a line of
 *   its own that only the caller writes, so a waiting thread spins on a line no claim touches.
 * ⛔⛔ ONE LINE FOR THE WHOLE POOL COST A LAUNCH ITS THREADS SQUARED. Every claim and every count was an atomic on the one
 *   line every waiting thread spun on, so each invalidated the line in every other core, and on a 128-core socket the
 *   claims crossed sixteen dies. `MEASURED` on the EPYC 9755's socket 0 (`launch_bench`, the pool alone,
 *   measurements/2026-12-22_x86_pool_epyc9755.md): an empty launch of 144 blocks took 5.2 us at 16 threads, 13.2 at 32 and
 *   144 at 126, and 4 GiB read through 126 threads in launches of 256 MiB ran at 49 GB/s against 304 at 64; the 4B's
 *   prompt and decode ran 3x slower at 127 threads than at 32.
 * ⛳ EIGHT CORES A GROUP IS AN EPYC CCD's (`REASONED`: Zen 3 to Zen 5 put eight cores on a die's L3, and Linux numbers
 *   them in a run on the 9755 — `/sys/.../cache/index3/shared_cpu_list` 0-7, 8-15, …). Where a box numbers its CPUs
 *   otherwise a group spans two L3s: the claims cost more, and the answer is the same — which thread runs a block never
 *   changes what the block computes. */
#define X86_AVX2__GROUP_CORES 8u
#define X86_AVX2__GROUPS_MAX (X86_AVX2__THREADS_MAX + 1u)

/* A group's line: the next block of its share, under the launch's generation, and how many of its blocks are done. */
typedef struct x86_avx2__group {
    alignas(64) uint64_t next;                 /* the launch's generation above, the group's next block number below */
    uint32_t          done;                    /* blocks of the group's share finished, by whichever thread ran them */
} x86_avx2__group;
static_assert(sizeof(x86_avx2__group) == 64u, "a group's counters are a line of their own");

typedef struct x86_avx2__pool {
    uint32_t          workers;                 /* threads beside the caller */
    int               cpu[X86_AVX2__THREADS_MAX];
    sys_os__thread   thread[X86_AVX2__THREADS_MAX];
    uint16_t          group_of[X86_AVX2__THREADS_MAX];   /* each thread's group */
    uint32_t          groups;                  /* how many groups */
    uint32_t          seats[X86_AVX2__GROUPS_MAX + 1u];  /* group k's seats are [seats[k], seats[k + 1]) of seats[groups] */
    uint32_t          caller_group;            /* the group whose share the caller takes first, on the whole machine */
    sys_os__lock     lock;
    sys_os__condition wake;
    sys_os__lock     caller;                  /* held from a launch's job written to its last block done (▶ run_body) */
    int               started;
    int               node;                    /* the NUMA node it and its memory are on, or -1: every one */
    sys_os__cpus     own;                     /* the whole machine's: the CPUs of the caller's core, left free for it */
    sys_os__cpus     worked;                  /* ...and the CPUs of the cores the threads are on, siblings included */
    /* the job: written by the caller alone, once a launch, and read by every thread it wakes */
    alignas(64) void (*fn)(void*);
    void*             arg;
    uint32_t          blocks;
    uint32_t          generation;              /* one a launch, so a thread knows there is new work */
    x86_avx2__group   group[X86_AVX2__GROUPS_MAX];
} x86_avx2__pool;
static_assert(offsetof(x86_avx2__pool, generation) + sizeof(uint32_t) - offsetof(x86_avx2__pool, fn) <= 64u,
              "the job is one cache line");

static x86_avx2__pool x86_avx2__zzprivate_pools[X86_AVX2__DEVICES_MAX];
static sys_os__lock x86_avx2__zzprivate_pools_lock = SYS_OS__LOCK_INIT;
/* the device the calling thread has bound — whose pool its launches run on, and whose node its memory is on */
static __thread uint32_t x86_avx2__zzpackage_device = 0u;
/* the block a thread is running, and how many the launch has — what nn's `block()` / `blocks()` answer */
static __thread uint32_t x86_avx2__zzpackage_block  = 0u;
static __thread uint32_t x86_avx2__zzpackage_blocks = 1u;

/* Group k's share of a launch of `blocks`: the blocks [*low, *high), in proportion to its seats. */
static inline void x86_avx2__zzprivate_share(const x86_avx2__pool* scores, uint32_t k, uint32_t blocks, uint32_t* low, uint32_t* high) {
    const uint64_t all = scores->seats[scores->groups];
    *low  = (uint32_t)((uint64_t)blocks * scores->seats[k] / all);
    *high = (uint32_t)((uint64_t)blocks * scores->seats[k + 1u] / all);
}

/* Take runs of group k's share of launch `generation` until there are none left.
 * ⛔ THE CLAIM CARRIES THE GENERATION, AND THAT IS NOT DECORATION: a thread that wakes late for one launch while the
 *   caller is setting up the next would otherwise take a block number of the NEW launch from a counter being reset under
 *   it, and a block could run twice — which for an in-place door (a residual `add` into its own input) is a wrong answer,
 *   not wasted work. A claim is a compare-and-swap on (generation, block), so it succeeds only for the launch the thread
 *   woke for; a group whose share in the new launch is empty is never reset, and a late thread's share of it, reckoned
 *   from the new launch's size, is empty too.
 * ⭐ A RUN OF BLOCKS A CLAIM, NOT ONE: a small door launches hundreds of blocks of a few elements each, and a claim is a
 *   compare-and-swap on a line the group's threads share. `MEASURED`: zeroing 8192 halves cost 58-91 us when each claim
 *   was one block, most of it the claims. Four runs a seat keep a slow thread from holding the rest. */
static inline void x86_avx2__zzprivate_take_group(x86_avx2__pool* scores, uint32_t generation, uint32_t blocks, uint32_t k) {
    uint32_t low, high;
    x86_avx2__zzprivate_share(scores, k, blocks, &low, &high);
    if (low >= high) return;
    x86_avx2__group* line = &scores->group[k];
    const uint32_t seats = scores->seats[k + 1u] - scores->seats[k];
    const uint32_t run = (high - low) / (4u * seats) > 1u ? (high - low) / (4u * seats) : 1u;
    for (;;) {
        uint64_t v = __atomic_load_n(&line->next, __ATOMIC_ACQUIRE);
        uint32_t b;
        do {
            if ((uint32_t)(v >> 32) != generation) return;
            b = (uint32_t)v;
            if (b >= high) return;
        } while (!__atomic_compare_exchange_n(&line->next, &v, v + (uint64_t)run, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE));
        const uint32_t end = b + run < high ? b + run : high;
        for (uint32_t i = b; i < end; ++i) {
            x86_avx2__zzpackage_block = i; x86_avx2__zzpackage_blocks = blocks;
            scores->fn(scores->arg);
        }
        __atomic_fetch_add(&line->done, end - b, __ATOMIC_RELEASE);
    }
}
/* A thread's part of launch `generation`: its own group's share, then whatever is left of the others', the next group
 *   first, so the threads of a group that finishes early help one that is behind. */
static inline void x86_avx2__zzprivate_take(x86_avx2__pool* scores, uint32_t generation, uint32_t k) {
    /* read only once the generation names this launch: the caller writes the size before it */
    const uint32_t blocks = __atomic_load_n(&scores->blocks, __ATOMIC_ACQUIRE);
    x86_avx2__zzprivate_take_group(scores, generation, blocks, k);
    for (uint32_t j = 1u; j < scores->groups; ++j)
        x86_avx2__zzprivate_take_group(scores, generation, blocks, (k + j) % scores->groups);
}

/* ⭐ HOW LONG A THREAD STAYS AWAKE AFTER ITS LAST LAUNCH — `SILVANN_CPU_SPIN_US`, 5000 unless set.
 * ⛔⛔ IT WAS ~100 us (20,000 pauses of 5.1 ns on node03), AND ON A MACHINE WHOSE CORES CLOCK DOWN WHEN IDLE THAT IS THE
 *   WHOLE STORY OF A MIXED DEVICE TOKEN. `MEASURED`, the disjoint 35B (two MI50s and this pool, one program a
 *   token): between one layer's expert step and the next the cards work for ~2 ms, the pool's threads slept, their cores
 *   fell from 3.3 to 1.2 GHz (`schedutil`), and every expert step ran at the low clock — 50-55 ms of the token against
 *   ~20 alone. Awake for 1 ms: 76-79 ms a token; 5 ms: 67-72; 25 ms or forever: 66-70; the old ~100 us: 93-101.
 * ⛳ A WINDOW IN TIME, NOT A COUNT OF PAUSES: a pause is 5 ns on this Broadwell and ~40 on later cores. Past it the thread
 *   sleeps, so an idle engine still costs no core. */
static inline uint64_t x86_avx2__zzprivate_now_ns(void) {
    struct timespec t;
    sys_os__clock__read(&t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
static inline uint64_t x86_avx2__zzprivate_spin_ns(void) {
    static uint64_t ns = 0ull;
    if (ns == 0ull) {
        const char* s = getenv("SILVANN_CPU_SPIN_US");
        const long us = s ? strtol(s, 0, 10) : 5000;
        ns = (uint64_t)(us > 0 ? us : 1) * 1000ull;
    }
    return ns;
}

/* A worker: wait for a generation it has not seen, take blocks, wait again. It stays awake a while first — launches
 * come back to back inside a layer, and a mixed token comes back within milliseconds — and then sleeps. */
static void* x86_avx2__zzprivate_worker(void* a) {
    x86_avx2__pool* p = &x86_avx2__zzprivate_pools[(uintptr_t)a >> 16];
    const int i = (int)((uintptr_t)a & 0xFFFFu);
    sys_os__cpu__pin_thread(p->cpu[i]);
    const uint64_t window = x86_avx2__zzprivate_spin_ns();
    uint32_t seen = 0u;
    for (;;) {
        uint32_t g = __atomic_load_n(&p->generation, __ATOMIC_ACQUIRE);
        const uint64_t since = x86_avx2__zzprivate_now_ns();
        for (uint32_t spin = 1u; g == seen; ++spin) {
            _mm_pause();
            g = __atomic_load_n(&p->generation, __ATOMIC_ACQUIRE);
            if ((spin & 255u) == 0u && x86_avx2__zzprivate_now_ns() - since > window) break;   /* the clock, now and then */
        }
        if (g == seen) {
            sys_os__lock__take(&p->lock);
            while ((g = __atomic_load_n(&p->generation, __ATOMIC_ACQUIRE)) == seen) sys_os__condition__wait(&p->wake, &p->lock);
            sys_os__lock__give(&p->lock);
        }
        seen = g;
        x86_avx2__zzprivate_take(p, g, p->group_of[i]);
    }
    return 0;
}

/* ── WHERE: the CPUs this process may use, and the nodes they are on ───────────────────────────────── */
enum { X86_AVX2__ZZPRIVATE_CPUS = 1024, X86_AVX2__ZZPRIVATE_NODES = 64 };
/* ⛳ READ ONCE, BEFORE ANY THREAD IS PINNED: binding a socket device pins the thread that binds it, and a thread's
 *   affinity is what `sys_os__cpus__of_thread` answers — so a later read on a pinned thread would see one core. */
static sys_os__cpus x86_avx2__zzprivate_allowed;
static int       x86_avx2__zzprivate_cpu_node[X86_AVX2__ZZPRIVATE_CPUS];
static int       x86_avx2__zzprivate_node[X86_AVX2__DEVICES_MAX - 1u];   /* socket device 1 + s is node [s] */
static uint32_t  x86_avx2__zzprivate_nodes = 0u;
static sys_os__once x86_avx2__zzprivate_where_once = SYS_OS__ONCE_INIT;
static void x86_avx2__zzprivate_where(void) {
    sys_os__cpus__clear(&x86_avx2__zzprivate_allowed);
    if (!sys_os__cpus__of_thread(&x86_avx2__zzprivate_allowed)) return;
    int seen[X86_AVX2__ZZPRIVATE_NODES] = {0};
    for (int cpu = 0; cpu < X86_AVX2__ZZPRIVATE_CPUS && cpu < SYS_OS__CPUS_MOST; ++cpu) {
        x86_avx2__zzprivate_cpu_node[cpu] = -1;
        if (!sys_os__cpus__has(&x86_avx2__zzprivate_allowed, cpu)) continue;
        const int n = sys_os__cpu__node(cpu);
        if (n >= 0 && n < X86_AVX2__ZZPRIVATE_NODES) { x86_avx2__zzprivate_cpu_node[cpu] = n; seen[n] = 1; }
    }
    for (int n = 0; n < X86_AVX2__ZZPRIVATE_NODES && x86_avx2__zzprivate_nodes < X86_AVX2__DEVICES_MAX - 1u; ++n)
        if (seen[n]) x86_avx2__zzprivate_node[x86_avx2__zzprivate_nodes++] = n;
    /* one node is the whole machine already: no socket devices beside device 0 */
    if (x86_avx2__zzprivate_nodes < 2u) x86_avx2__zzprivate_nodes = 0u;
}
/* How many devices: the whole machine, and a socket device a node when there is more than one. */
static inline uint32_t x86_avx2__zzpackage_devices(void) {
    sys_os__once__run(&x86_avx2__zzprivate_where_once, x86_avx2__zzprivate_where);
    return 1u + x86_avx2__zzprivate_nodes;
}
/* The node device `index` is on, or -1 for the whole machine. */
static inline int x86_avx2__zzpackage_node_of(uint32_t index) {
    sys_os__once__run(&x86_avx2__zzprivate_where_once, x86_avx2__zzprivate_where);
    return index == 0u || index > x86_avx2__zzprivate_nodes ? -1 : x86_avx2__zzprivate_node[index - 1u];
}

/* ── HOW MANY: the free physical cores of the device ───────────────────────────────────────────────── */
/* ⛳ THE TOPOLOGY IN ONE PLACE: a CPU's package and physical core, the system's (`sys_os__cpu__core`). Where they cannot
 *   be read — a container without `/sys` — the CPU counts as a core of its own on package 0, so the pool has a thread
 *   a free CPU; unread, every CPU would match one unknown core and the pool would be the caller alone. */
static inline void x86_avx2__zzprivate_core_of(int cpu, int* pkg, int* id) {
    sys_os__cpu__core(cpu, pkg, id);
    if (*pkg < 0 || *id < 0) { *pkg = 0; *id = X86_AVX2__ZZPRIVATE_CPUS + cpu; }
}
/* The pool's threads' CPUs and groups into the pool, and their count. On the whole machine the caller's own core is left
 * out, as it always was — it runs blocks too; on a node every free core has a thread, and the caller runs none. */
static inline uint32_t x86_avx2__zzprivate_size(x86_avx2__pool* scores, int node) {
    int* cpus_out = scores->cpu;
    sys_os__cpus* own = &scores->own;
    sys_os__cpus* worked = &scores->worked;
    enum { MOST = X86_AVX2__ZZPRIVATE_CPUS };
    static unsigned long long b0[MOST], t0[MOST], b1[MOST], t1[MOST];
    memset(b0, 0, sizeof b0); memset(t0, 0, sizeof t0); memset(b1, 0, sizeof b1); memset(t1, 0, sizeof t1);
    sys_os__cpu__ticks(b0, t0, MOST);
    const struct timespec nap = { 0, 50 * 1000 * 1000 };
    sys_os__thread__sleep(&nap);
    sys_os__cpu__ticks(b1, t1, MOST);
    /* per physical core (package, core id): its first allowed CPU, and whether every CPU of it is idle */
    int core_cpu[MOST], core_pkg[MOST], core_id[MOST], core_busy[MOST], core_of[MOST], cores = 0;
    for (int cpu = 0; cpu < MOST; ++cpu) core_of[cpu] = -1;
    for (int cpu = 0; cpu < MOST && cpu < SYS_OS__CPUS_MOST; ++cpu) {
        if (!sys_os__cpus__has(&x86_avx2__zzprivate_allowed, cpu)) continue;
        if (node >= 0 && x86_avx2__zzprivate_cpu_node[cpu] != node) continue;
        int pkg, id;
        x86_avx2__zzprivate_core_of(cpu, &pkg, &id);
        const unsigned long long dt = t1[cpu] - t0[cpu], db = b1[cpu] - b0[cpu];
        const int busy = dt > 0ull && db * 2ull > dt;
        int k = 0;
        while (k < cores && !(core_pkg[k] == pkg && core_id[k] == id)) ++k;
        if (k == cores) { core_cpu[k] = cpu; core_pkg[k] = pkg; core_id[k] = id; core_busy[k] = 0; ++cores; }
        core_busy[k] |= busy;
        core_of[cpu] = k;
    }
    /* each core's group: its package, and its place among the package's cores in CPU order cut in runs of
     *   X86_AVX2__GROUP_CORES (▶ the groups, above) */
    int core_group[MOST], max_pkg = 0, max_group = 0;
    for (int k = 0; k < cores; ++k) {
        int rank = 0;
        for (int j = 0; j < k; ++j) rank += core_pkg[j] == core_pkg[k];
        core_group[k] = rank / (int)X86_AVX2__GROUP_CORES;
        if (core_pkg[k] > max_pkg) max_pkg = core_pkg[k];
        if (core_group[k] > max_group) max_group = core_group[k];
    }
    /* the free cores spread over the packages and their groups: the first free core of each group, the packages in turn
     *   (group 0 of package 0, of package 1, group 1 of package 0, …), then the second of each, … — so a pool capped below
     *   the machine still draws on every die's link to the memory */
    int order[MOST], n = 0;
    for (int round = 0; n < cores && round < (int)X86_AVX2__GROUP_CORES * cores; ++round) {
        int added = 0;
        for (int group = 0; group <= max_group; ++group)
            for (int pkg = 0; pkg <= max_pkg; ++pkg) {
                int seen = 0;
                for (int k = 0; k < cores; ++k)
                    if (core_pkg[k] == pkg && core_group[k] == group && !core_busy[k] && seen++ == round) { order[n++] = core_cpu[k]; ++added; }
            }
        if (added == 0) break;
    }
    /* on the whole machine, minus the caller's own core; capped by the setting */
    const int self = node >= 0 ? -1 : sys_os__cpu__now();
    const uint32_t caller = node >= 0 ? 0u : 1u;             /* whether the caller is one of the threads */
    uint32_t workers = 0u;
    const char* cap_s = getenv("SILVANN_CPU_THREADS");
    long cap = cap_s ? strtol(cap_s, 0, 10) : 0;
    /* ⛔⛔ A PROCESS LIMITED TO A SHARE OF THE MACHINE'S TIME HAS ONLY THAT SHARE, WHATEVER CORES IT MAY RUN ON. A container's
     *   cgroup may let it run on every core and still stop all of its threads, for the rest of each 100 ms period, once they
     *   have used the CPUs' worth of time it was given — and threads that spin between launches use it all. A launch then
     *   waits tens of milliseconds for a thread that is not allowed to run. `MEASURED` on the EPYC 9755 rental
     *   (`/sys/fs/cgroup/cpu.max` "2720000 100000", 27 CPUs' worth of 256; measurements/2026-12-22_x86_pool_epyc9755.md):
     *   a pool of 126 threads on socket 0 had empty launches of 3.3-8.7 us at the median and 83 ms at the longest, and read
     *   4 GiB at 49 GB/s against 516 at 96 threads; the cgroup's `nr_throttled` read 29,501 of 101,934 periods since the
     *   container started. So without the setting the pool and its caller take at most the CPUs' worth the system gives
     *   the process (`sys_os__cpus__quota`), shared between the socket devices on a socket device; the setting, when it is
     *   given, is the person's own. */
    if (cap <= 0) {
        const int quota = sys_os__cpus__quota();
        if (quota > 0) {
            const long devices = node >= 0 && x86_avx2__zzprivate_nodes > 0u ? (long)x86_avx2__zzprivate_nodes : 1;
            cap = quota / devices > 0 ? quota / devices : 1;
        }
    }
    /* ⛔ THE CALLER'S CORE, NOT ITS CPU: `order` holds each core's first CPU, and a caller on the core's second hyperthread
     *   matched none of them — the pool then took the first cores, the caller's among them, and the caller shared a core
     *   with a pool thread for the whole run. `MEASURED` (the 35B on the CPU alone, four cores, the pool's report and the
     *   caller's CPU each run): with the pool on CPUs 0 1 2 and the caller on CPU 4 — core 0's other half — 7.60 tokens/s;
     *   with the caller's core left out, the same caller CPU, 8.98, as every other run. */
    const int self_core = self >= 0 && self < MOST ? core_of[self] : -1;
    for (int k = 0; k < n && workers < X86_AVX2__THREADS_MAX; ++k) {
        if (self_core >= 0 && core_of[order[k]] == self_core) continue;
        if (cap > 0 && (long)(workers + caller) >= cap) break;
        cpus_out[workers++] = order[k];
    }
    if (caller == 1u && n > 0 && workers + 1u > (uint32_t)n) workers = (uint32_t)n - 1u;
    /* the CPUs of the threads' cores, and on the whole machine those of the caller's own core when it is free */
    sys_os__cpus__clear(own); sys_os__cpus__clear(worked);
    for (uint32_t w = 0u; w < workers; ++w)
        for (int cpu = 0; cpu < MOST && cpu < SYS_OS__CPUS_MOST; ++cpu)
            if (core_of[cpu] >= 0 && core_of[cpu] == core_of[cpus_out[w]]) sys_os__cpus__add(worked, cpu);
    if (self >= 0 && self < MOST && core_of[self] >= 0 && !core_busy[core_of[self]] && !sys_os__cpus__has(worked, self))
        for (int cpu = 0; cpu < MOST && cpu < SYS_OS__CPUS_MOST; ++cpu)
            if (core_of[cpu] == core_of[self]) sys_os__cpus__add(own, cpu);
    /* the groups the threads are in, numbered in the order they first appear, and the caller's: its own core's group when
     *   a thread shares it, else the first */
    int group_key[X86_AVX2__GROUPS_MAX];
    uint32_t count[X86_AVX2__GROUPS_MAX], groups = 0u;
    for (uint32_t w = 0u; w < workers; ++w) {
        const int k = core_of[cpus_out[w]];
        const int key = core_pkg[k] * MOST + core_group[k];
        uint32_t g = 0u;
        while (g < groups && group_key[g] != key) ++g;
        if (g == groups) { group_key[g] = key; count[g] = 0u; ++groups; }
        ++count[g];
        scores->group_of[w] = (uint16_t)g;
    }
    if (groups == 0u) { group_key[0] = -1; count[0] = 0u; groups = 1u; }
    scores->caller_group = 0u;
    if (caller == 1u) {
        if (self_core >= 0)
            for (uint32_t g = 0u; g < groups; ++g)
                if (group_key[g] == core_pkg[self_core] * MOST + core_group[self_core]) scores->caller_group = g;
        ++count[scores->caller_group];
    }
    scores->groups = groups;
    scores->seats[0] = 0u;
    for (uint32_t g = 0u; g < groups; ++g) scores->seats[g + 1u] = scores->seats[g] + count[g];
    return workers;
}

/* The pool of the device the calling thread has bound, stood up the first time: sized, a thread pinned to each
 * chosen core. */
static inline x86_avx2__pool* x86_avx2__zzpackage_start(void) {
    const uint32_t device = x86_avx2__zzpackage_device < x86_avx2__zzpackage_devices() ? x86_avx2__zzpackage_device : 0u;
    x86_avx2__pool* p = &x86_avx2__zzprivate_pools[device];
    if (__atomic_load_n(&p->started, __ATOMIC_ACQUIRE)) return p;
    sys_os__lock__take(&x86_avx2__zzprivate_pools_lock);
    if (!p->started) {
        sys_os__lock__init(&p->lock);
        sys_os__lock__init(&p->caller);
        sys_os__condition__init(&p->wake);
        p->node = x86_avx2__zzpackage_node_of(device);
        p->workers = x86_avx2__zzprivate_size(p, p->node);
        for (uint32_t i = 0u; i < p->workers; ++i)
            if (!sys_os__thread__start(&p->thread[i], x86_avx2__zzprivate_worker, (void*)(uintptr_t)((device << 16) | i))) { p->workers = i; break; }
        /* ⛳ `SILVANN_CPU_POOL_REPORT=1` says what was chosen: the size is decided from the machine's load at
         *   the moment of binding, so the one way to know it is to be told. */
        if (getenv("SILVANN_CPU_POOL_REPORT") != 0) {
            fprintf(stderr, "x86_avx2: device %u (node %d), a pool of %u thread(s) %s, on CPUs", device, p->node, p->workers,
                    p->node >= 0 ? "and the caller waiting" : "beside the caller");
            for (uint32_t i = 0u; i < p->workers; ++i) fprintf(stderr, " %d", p->cpu[i]);
            fprintf(stderr, "; %u group(s) of seats", p->groups);
            for (uint32_t g = 0u; g < p->groups; ++g) fprintf(stderr, " %u", p->seats[g + 1u] - p->seats[g]);
            fprintf(stderr, "; the system's limit %d CPUs' worth (0: none)\n", sys_os__cpus__quota());
        }
        __atomic_store_n(&p->started, 1, __ATOMIC_RELEASE);
    }
    sys_os__lock__give(&x86_avx2__zzprivate_pools_lock);
    return p;
}

/* How many threads a launch on the calling thread's device runs on: its pool's, and on the whole machine its own. */
static inline uint32_t x86_avx2__zzpackage_threads(void) {
    const x86_avx2__pool* p = x86_avx2__zzpackage_start();
    return p->workers + (p->node >= 0 ? 0u : 1u);
}

/* ⭐ BINDING A DEVICE: the thread's launches go to that device's pool from here on. The thread is not moved. */
static inline void x86_avx2__zzpackage_bind(uint32_t device) {
    x86_avx2__zzpackage_device = device;
    (void)x86_avx2__zzpackage_start();
}

/* ⭐ ONE LAUNCH: `blocks` runs of `fn(arg)`, spread over the pool and the caller, returning when all are done.
 * ⛳ One launch at a time a pool: the caller is the worker that bound its device, and nn's doors are called from
 * it in order. Two workers on two devices launch at once, each on its own pool. */
static inline void x86_avx2__zzprivate_run_body(uint32_t blocks, void (*fn)(void*), void* arg);
static inline void x86_avx2__zzprivate_launch(x86_avx2__pool* p, uint32_t blocks, void (*fn)(void*), void* arg);
static inline void x86_avx2__zzpackage_run(uint32_t blocks, void (*fn)(void*), void* arg) {
    x86_avx2__zzprivate_run_body(blocks, fn, arg);
}

/* ⭐ ON THE WHOLE MACHINE THE CALLER RUNS ITS SHARE ON ITS OWN CORE. The pool leaves the caller's core free for it (▶ the
 *   sizing), but the caller is never pinned — a thread is where the scheduler puts it — and the scheduler is free to move it
 *   later onto a sibling of a pool thread's core, where two of a launch's runners share a core while another idles: the
 *   placement a bad sizing gave, 131 against 110 ms a 35B token on the CPU alone (`MEASURED`, ▶ the sizing). So a launch
 *   that finds its caller on a pool thread's core moves it to its own for the launch and hands its affinity back after: a
 *   `sys_os__cpu__now` a launch, and a move only when the caller was misplaced (`REASONED`; the case after a good sizing is not
 *   one this box has been seen to produce). */
static inline bool x86_avx2__zzprivate_caller_to_own(const x86_avx2__pool* scores, sys_os__cpus* saved) {
    if (scores->node >= 0 || sys_os__cpus__count(&scores->own) == 0) return false;
    const int cpu = sys_os__cpu__now();
    if (cpu < 0 || cpu >= SYS_OS__CPUS_MOST || !sys_os__cpus__has(&scores->worked, cpu)) return false;
    return sys_os__cpus__of_thread(saved) && sys_os__cpus__to_thread(&scores->own);
}
/* ⛔⛔ ONE CALLER A POOL AT A TIME. A launch writes the pool's job and counters and waits for its blocks; two threads that
 *   bound the same device — two workers of one model on the CPU family's one device, DeepSeek's dense part and its experts
 *   on the CPU alone — launched at once, and the second's job overwrote the first's: the first's blocks ran the second's
 *   function, or its call ran on after its caller had returned and its arguments were gone. `MEASURED` on node03:
 *   DeepSeek on the CPU alone segfaulted in its prompt, a write to address 4 in the rotation's blocks, a read in the
 *   grouped products' (measurements/2026-10-27_nn133_deepseek_disk_node03.md). So a launch holds its pool's `caller`
 *   from its job written to its last block done, and a second caller waits its turn; a launch run on the caller's thread
 *   alone (no workers, one block) shares nothing and takes none. */
static inline void x86_avx2__zzprivate_run_body(uint32_t blocks, void (*fn)(void*), void* arg) {
    x86_avx2__pool* p = x86_avx2__zzpackage_start();
    if (blocks == 0u) return;
    const bool shared = p->workers != 0u && blocks > 1u;
    if (shared) sys_os__lock__take(&p->caller);
    sys_os__cpus saved;
    const bool moved = shared && x86_avx2__zzprivate_caller_to_own(p, &saved);
    x86_avx2__zzprivate_launch(p, blocks, fn, arg);
    if (moved) (void)sys_os__cpus__to_thread(&saved);
    if (shared) sys_os__lock__give(&p->caller);
}
static inline void x86_avx2__zzprivate_launch(x86_avx2__pool* p, uint32_t blocks, void (*fn)(void*), void* arg) {
    if (p->workers == 0u || blocks == 1u) {
        for (uint32_t b = 0u; b < blocks; ++b) { x86_avx2__zzpackage_block = b; x86_avx2__zzpackage_blocks = blocks; fn(arg); }
        x86_avx2__zzpackage_block = 0u; x86_avx2__zzpackage_blocks = 1u;
        return;
    }
    /* ⛔⛔ THE COUNTERS FIRST, NAMING THE NEW GENERATION, THEN THE JOB, THEN THE GENERATION THAT WAKES THEM.
     *   With the job written first, a worker still taking blocks of the LAST launch read the counter's old
     *   generation — still its own — and the NEW launch's `blocks`: a block number past the old launch's end
     *   passed the bound, the claim won, and the worker ran the NEW `fn` on it. That block then ran again in
     *   its own launch, and `done` ran ahead so the caller could return with a block still running.
     *   `MEASURED`: harmless while the doors were slow; once the layer's doors were all AVX2 and
     *   back to back, one 35B prompt in four drifted — layer 32 at 0.199 against 0.133 — because a DeltaNet
     *   step and a residual sum write in place, and running twice is a wrong answer. Counters first: a late
     *   worker sees a generation that is not its own and leaves before it reads anything else.
     * ⛔ "FIRST" IS THE FENCE'S, NOT THE STATEMENTS' ORDER. A release store orders what comes before it, not what comes
     *   after: x86 shows every core its stores in program order, but the compiler may still move the job's stores above
     *   the counters', and Arm's processors may show them first — `arm_base`'s pool, this one's port, ran blocks twice
     *   and crashed for it (`MEASURED` measurements/2026-11-10_arm_pool_order_gb10.md). The fence keeps the counters
     *   before the job, and on x86 it is no instruction: a worker that reads the new `blocks` (an acquire load) finds
     *   the new counters in its claims, which fail. */
    const uint32_t g = __atomic_load_n(&p->generation, __ATOMIC_RELAXED) + 1u;
    for (uint32_t k = 0u; k < p->groups; ++k) {
        uint32_t low, high;
        x86_avx2__zzprivate_share(p, k, blocks, &low, &high);
        if (low >= high) continue;
        __atomic_store_n(&p->group[k].done, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&p->group[k].next, ((uint64_t)g << 32) | low, __ATOMIC_RELEASE);
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    p->fn = fn; p->arg = arg;
    __atomic_store_n(&p->blocks, blocks, __ATOMIC_RELEASE);
    sys_os__lock__take(&p->lock);
    __atomic_store_n(&p->generation, g, __ATOMIC_RELEASE);
    sys_os__condition__wake_all(&p->wake);
    sys_os__lock__give(&p->lock);
    if (p->node < 0) x86_avx2__zzprivate_take(p, g, p->caller_group);   /* on a node the caller only waits */
    /* every group's share done, each counted on its own line */
    for (uint32_t k = 0u; k < p->groups; ++k) {
        uint32_t low, high;
        x86_avx2__zzprivate_share(p, k, blocks, &low, &high);
        while (__atomic_load_n(&p->group[k].done, __ATOMIC_ACQUIRE) < high - low) _mm_pause();
    }
    x86_avx2__zzpackage_block = 0u; x86_avx2__zzpackage_blocks = 1u;
}

#endif /* SILVANN__SILICON_FAMILIES_X86_AVX2_PRIMITIVES_POOL_CUH */
