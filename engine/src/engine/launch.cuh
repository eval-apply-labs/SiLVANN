#ifndef SILVANN__ENGINE_LAUNCH_CUH
#define SILVANN__ENGINE_LAUNCH_CUH
/* ══ ⭐⭐⭐ HOW A KERNEL IS STARTED, WRITTEN ONCE ═══════════════════════════════════════════════════════
 *
 * ⚖ *"do the rearrangement, sys and the evaluator go host."*
 *
 * The engine's kernels are functions the host runs, a thread for each worker, and every launch goes
 * through one of the three macros below. This file is that seam, so what a launch means is stated in ONE
 * place rather than at every site. The sites are counted, not written down here — outside this file,
 * `grep -rn 'ENGINE__LAUNCH_\(ONE\|MANY\|RESIDENT\)(' engine` — and the claim gate's
 * `launch_width` rule counts the same thing and fails a launch that bypasses the seam.
 *
 * ⛔⛔ **AND THE SHAPES ARE NOT THE SAME TRANSLATION, WHICH IS THE WHOLE REASON THERE ARE SEVERAL
 * MACROS.** One worker doing one thing is a FUNCTION CALL. Many workers are not a loop:
 * ```
 *   engine__machine__reside_body   every worker parks in `engine__opcodes__await_instructions`, running what its queue is
 *                        given, until `stop` is written
 * ```
 * ⇒ ★★ **RUNNING THOSE SEQUENTIALLY DEADLOCKS** (`REASONED`). Called in order, worker 0 runs first and never
 * returns, and a program on it that schedules work on worker 1 waits for a worker that will not start. The workers are CONCURRENT PARTICIPANTS, not iterations, so the host form of a
 * many-worker launch is a THREAD POOL.
 * ⛳ AND NOTHING WOULD SAY SO: a parked worker's wait on the stop word is unbounded, so nothing in the
 * engine detects or breaks a worker that never starts — the process hangs forever with no suspect.
 * A sequential loop here would be a worker that never starts, written on purpose.
 * ⛳ AND A THIRD SHAPE HAS ITS OWN MACRO: a launch whose workers outlive the call. A pool that joins before
 * returning would never return from one, so `ENGINE__LAUNCH_RESIDENT` starts its workers and leaves them
 * running, and standing down joins them. ▶ below.
 *
 * ⭐⭐ **AND IT WORKS BECAUSE THE ENGINE NEVER READS `blockIdx` OR `threadIdx`** (`grep -rnE
 * 'blockIdx|threadIdx' engine` finds only this sentence). Every kernel asks `sys__silicon__worker_id()`,
 * which is the seam, and the host backend answers it from a `__thread` slot; a worker is one thread, so
 * there is no thread index to ask about. ⇒ ★ THE KERNELS NEED NO GRID, because they never asked about one.
 */


#include "../operating_systems/os.cuh"   /* threads, locks and conditions: the system's */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ⛳ A KERNEL IS STARTED THROUGH AN ENTRY: a function of one pointer that unpacks the kernel's arguments
 * and calls it. A launch that starts more than one worker owes one, written beside the kernel, because C
 * has no way to carry a call with its arguments into a thread other than a function and a record. */
typedef void (*engine__launch__runner)(const void* args);

typedef struct {
    unsigned int        worker;
    engine__launch__runner run;
    const void*         args;
} engine__launch__runner_start;

/* ⭐ THE DEVICE EACH WORKER'S EVALUATOR IS ON — an evaluator is a fresh thread, and a thread starts on device 0 of every
 * family, so an evaluator binds its worker's device before it runs anything. The boot fills this in. */
static sys__silicon_family__id engine__launch__zzprivate_worker_family[SYS__SILICON__WORKERS_MAX];
static uint32_t                engine__launch__zzprivate_worker_device[SYS__SILICON__WORKERS_MAX];
static unsigned int            engine__launch__zzprivate_workers = 0u;
static inline void engine__launch__set_worker(unsigned int w, sys__silicon_family__id family, uint32_t device) {
    if (w >= SYS__SILICON__WORKERS_MAX) return;
    engine__launch__zzprivate_worker_family[w] = family;
    engine__launch__zzprivate_worker_device[w] = device;
    if (w + 1u > engine__launch__zzprivate_workers) engine__launch__zzprivate_workers = w + 1u;
}
static inline void engine__launch__forget_workers(void) { engine__launch__zzprivate_workers = 0u; }

/* A worker's thread, run: what a fresh thread starts with — its worker, acting as no other worker — and its worker's device
 * bound, then the body. */
static void engine__launch__zzprivate_begin(const engine__launch__runner_start* start) {
    sys__silicon__host_become_worker(start->worker);
    sys__silicon__host_act_as(-1);
    if (engine__launch__zzprivate_workers != 0u) {
        const unsigned int w = sys__silicon__worker();
        (void)sys__device__bind(engine__launch__zzprivate_worker_family[w], engine__launch__zzprivate_worker_device[w]);
    }
    start->run(start->args);
}

static void* engine__launch__zzprivate_enter(void* at) {
    engine__launch__zzprivate_begin((const engine__launch__runner_start*)at);
    return 0;
}

/* ⛔ A THREAD THAT CANNOT BE STARTED ENDS THE PROCESS. The threads already started may be parked
 * waiting on a stop word only a missing one would write, and that wait is never broken, so returning
 * would hang with no suspect; a process that stops and says why is the better of the two. */
static void engine__launch__zzprivate_refuse(unsigned int worker) {
    fprintf(stderr, "silvann: worker %u of a launch could not be started\n", worker);
    abort();
}

/* ══ ⭐⭐ THE THREADS ARE KEPT, PARKED BETWEEN LAUNCHES ═══════════════════════════════════════════════════
 * A many-worker launch hands its workers to threads started once and parked between launches, not to a thread a
 * worker started for the launch and joined after it: what a thread is given by the libraries it calls is not always
 * given back when it ends. `MEASURED` 2026-10-14 on node03 (measurements/2026-10-14_v080rc1_on_node03.md): with a
 * thread a worker every launch, the 35B with its experts on the CPU grew ~10 KB a launch without end — HIP's state for a
 * thread that binds a card — beside the scratch nn and the x86 family kept a thread, since given back.
 * ⛳ WHAT A FRESH THREAD HAD, A PARKED THREAD IS GIVEN AT EACH LAUNCH (`engine__launch__zzprivate_begin`): its worker, its
 *   worker's device bound, acting as no other worker. Worker-local storage outlives a launch either way, which is what
 *   the base cache's rule is for (▶ `sys__heap__zzprivate_base_cache`, `scripts/src_base_cache_gate.py`).
 * ⛳ ONE LAUNCH AT A TIME GOES THROUGH THE THREADS. A launch that finds them busy — started from inside one, or
 *   from another host thread — starts threads of its own for its workers and joins them (`engine__launch__zzprivate_fresh`),
 *   so neither waits on the other. A launch is synchronous either way: it returns when every worker has. */
static sys_os__lock       engine__launch__zzprivate_pool_one   = SYS_OS__LOCK_INIT;   /* held for a launch */
static sys_os__lock       engine__launch__zzprivate_pool_lock  = SYS_OS__LOCK_INIT;   /* guards the words below */
static sys_os__condition  engine__launch__zzprivate_pool_go    = SYS_OS__CONDITION_INIT;
static sys_os__condition  engine__launch__zzprivate_pool_done  = SYS_OS__CONDITION_INIT;
static sys_os__thread     engine__launch__zzprivate_pool_thread[SYS__SILICON__HOST_MAX_THREADS];
static unsigned long long  engine__launch__zzprivate_pool_born[SYS__SILICON__HOST_MAX_THREADS];   /* the launch it started at */
static unsigned int        engine__launch__zzprivate_pool_size  = 0u;     /* threads started */
static unsigned long long  engine__launch__zzprivate_pool_round = 0ull;   /* launches handed to them */
static unsigned int        engine__launch__zzprivate_pool_n     = 0u;     /* this launch's workers */
static unsigned int        engine__launch__zzprivate_pool_left  = 0u;     /* its workers not yet finished */
static engine__launch__runner engine__launch__zzprivate_pool_run   = 0;
static const void*         engine__launch__zzprivate_pool_args  = 0;

/* A parked thread: it waits for a launch it has not run, runs its worker where the launch has one, says so, and waits
 * again. A thread past the launch's workers sits it out. */
static void* engine__launch__zzprivate_parked(void* at) {
    const unsigned int b = (unsigned int)(uintptr_t)at;
    sys_os__lock__take(&engine__launch__zzprivate_pool_lock);
    unsigned long long seen = engine__launch__zzprivate_pool_born[b];
    for (;;) {
        while (engine__launch__zzprivate_pool_round == seen)
            sys_os__condition__wait(&engine__launch__zzprivate_pool_go, &engine__launch__zzprivate_pool_lock);
        seen = engine__launch__zzprivate_pool_round;
        if (b >= engine__launch__zzprivate_pool_n) continue;
        engine__launch__runner_start start;
        start.worker = b; start.run = engine__launch__zzprivate_pool_run; start.args = engine__launch__zzprivate_pool_args;
        sys_os__lock__give(&engine__launch__zzprivate_pool_lock);
        engine__launch__zzprivate_begin(&start);
        sys_os__lock__take(&engine__launch__zzprivate_pool_lock);
        if (--engine__launch__zzprivate_pool_left == 0u) sys_os__condition__wake_one(&engine__launch__zzprivate_pool_done);
    }
    return 0;
}

/* ⛳ A THREAD PER WORKER, ALL OF THEM GIVEN THE LAUNCH TOGETHER AND WAITED FOR. The count is published before any of
 * them runs so that a worker asking `sys__silicon__launch_width()` inside the body gets the real answer rather than a
 * count that grows as the workers start. A thread is started the first time a launch has its worker, and kept.
 * ⛔ AND `n <= 1` TAKES THE CALLER'S OWN THREAD RATHER THAN A PARKED ONE. Not for speed: a one-worker
 * machine is the shape every host suite runs, and a evaluator thread turns a debugger session
 * into two stacks for no reason. It is also the arm that keeps `become_runner(0)` on the path that a
 * single-worker build exercises. */
static inline void engine__launch__zzprivate_fresh(unsigned int n, engine__launch__runner run, const void* args);
static inline void engine__launch__spread(unsigned int n, engine__launch__runner run, const void* args) {
    if (n <= 1u) {
        sys__silicon__host_set_launch_width(1u);
        sys__silicon__host_become_worker(0u);
        run(args);
        return;
    }
    if (n > SYS__SILICON__HOST_MAX_THREADS || !sys_os__lock__try(&engine__launch__zzprivate_pool_one)) {
        engine__launch__zzprivate_fresh(n, run, args);
        return;
    }
    sys__silicon__host_set_launch_width(n);
    sys_os__lock__take(&engine__launch__zzprivate_pool_lock);
    for (; engine__launch__zzprivate_pool_size < n; ++engine__launch__zzprivate_pool_size) {
        const unsigned int b = engine__launch__zzprivate_pool_size;
        engine__launch__zzprivate_pool_born[b] = engine__launch__zzprivate_pool_round;
        if (!sys_os__thread__start(&engine__launch__zzprivate_pool_thread[b], engine__launch__zzprivate_parked, (void*)(uintptr_t)b))
            engine__launch__zzprivate_refuse(b);
    }
    engine__launch__zzprivate_pool_n = n; engine__launch__zzprivate_pool_run = run; engine__launch__zzprivate_pool_args = args;
    engine__launch__zzprivate_pool_left = n;
    ++engine__launch__zzprivate_pool_round;
    sys_os__condition__wake_all(&engine__launch__zzprivate_pool_go);
    while (engine__launch__zzprivate_pool_left != 0u)
        sys_os__condition__wait(&engine__launch__zzprivate_pool_done, &engine__launch__zzprivate_pool_lock);
    sys_os__lock__give(&engine__launch__zzprivate_pool_lock);
    sys_os__lock__give(&engine__launch__zzprivate_pool_one);
}

/* A launch the parked threads cannot take: a thread a worker, started together and joined. */
static inline void engine__launch__zzprivate_fresh(unsigned int n, engine__launch__runner run, const void* args) {
    sys__silicon__host_set_launch_width(n);
    sys_os__thread*              pool   = (sys_os__thread*)malloc(n * sizeof(sys_os__thread));
    engine__launch__runner_start* starts =
        (engine__launch__runner_start*)malloc(n * sizeof(engine__launch__runner_start));
    if (pool == 0 || starts == 0) engine__launch__zzprivate_refuse(0u);
    for (unsigned int b = 0; b < n; ++b) {
        starts[b].worker = b;
        starts[b].run   = run;
        starts[b].args  = args;
        if (!sys_os__thread__start(&pool[b], engine__launch__zzprivate_enter, &starts[b]))
            engine__launch__zzprivate_refuse(b);
    }
    for (unsigned int b = 0; b < n; ++b) sys_os__thread__join(pool[b]);
    free(starts);
    free(pool);
}

/* ⛳ A ONE-WORKER LAUNCH NEEDS NO THREAD OF ITS OWN: it is the caller's own thread calling the kernel, so the call is
 * written out and the arguments are evaluated once, as a launch evaluates them. It still says how many
 * workers there are, because a launch that only named its worker would leave the count from whatever
 * ran before it, and a worker asking `sys__silicon__launch_width()` would be told about workers that are
 * not there. */
#define ENGINE__LAUNCH_ONE(kernel, ...)                                                                   \
    do {                                                                                               \
        sys__silicon__host_set_launch_width(1u);                                                       \
        sys__silicon__host_become_worker(0u);                                                          \
        kernel(__VA_ARGS__);                                                                           \
    } while (0)
#define ENGINE__LAUNCH_MANY(run, n, args)       engine__launch__spread((unsigned int)(n), (run), (args))

/* ══ ⭐⭐ A LAUNCH THAT OUTLIVES THE CALL ══════════════════════════════════════════════════════════════
 * A resident launch parks every worker until somebody outside writes its stop word, and the only writer
 * is a call the host makes AFTER the launch has returned. `spread` joins its workers before it returns,
 * so a resident launch through it never returns at all — the caller waits on workers that wait on the
 * caller, and nothing faults. So a resident launch has its own pair:
 *     ENGINE__LAUNCH_RESIDENT(run, n, args, bytes)   starts n workers and returns with them still running
 *     engine__launch__join_resident()                waits for them, once the stop word has been written
 * ⛔ THE WORKERS ARE THREADS EVEN AT n = 1, because the caller's own thread is the one that must come
 *   back. ⛔ AND THE ARGUMENTS ARE COPIED HERE, because the workers outlive the frame that named them.
 * ⛳ ONE RESIDENT LAUNCH AT A TIME — the engine refuses a second while one is up — so the pool is one
 *   list. ⚠ Standing down is owed before exit, which is what shutting the engine down does. */
#define ENGINE__LAUNCH__RESIDENT_ARG_BYTES 64u
static sys_os__thread*              engine__launch__zzprivate_resident        = 0;
static engine__launch__runner_start* engine__launch__zzprivate_resident_starts = 0;
static unsigned int                  engine__launch__zzprivate_resident_count  = 0;
static unsigned char engine__launch__zzprivate_resident_args[ENGINE__LAUNCH__RESIDENT_ARG_BYTES];

static inline bool engine__launch__start_resident(unsigned int n, engine__launch__runner run,
                                               const void* args, size_t bytes) {
    if (bytes > sizeof engine__launch__zzprivate_resident_args) return false;
    if (n == 0u) n = 1u;
    memcpy(engine__launch__zzprivate_resident_args, args, bytes);
    engine__launch__zzprivate_resident        = (sys_os__thread*)malloc(n * sizeof(sys_os__thread));
    engine__launch__zzprivate_resident_starts =
        (engine__launch__runner_start*)malloc(n * sizeof(engine__launch__runner_start));
    if (engine__launch__zzprivate_resident == 0 || engine__launch__zzprivate_resident_starts == 0)
        engine__launch__zzprivate_refuse(0u);
    sys__silicon__host_set_launch_width(n);
    for (unsigned int b = 0; b < n; ++b) {
        engine__launch__zzprivate_resident_starts[b].worker = b;
        engine__launch__zzprivate_resident_starts[b].run   = run;
        engine__launch__zzprivate_resident_starts[b].args  = engine__launch__zzprivate_resident_args;
        if (!sys_os__thread__start(&engine__launch__zzprivate_resident[b], engine__launch__zzprivate_enter, &engine__launch__zzprivate_resident_starts[b]))
            engine__launch__zzprivate_refuse(b);
        engine__launch__zzprivate_resident_count = b + 1u;
    }
    return true;
}

static inline bool engine__launch__join_resident(void) {
    for (unsigned int b = 0; b < engine__launch__zzprivate_resident_count; ++b)
        sys_os__thread__join(engine__launch__zzprivate_resident[b]);
    free(engine__launch__zzprivate_resident_starts);
    free(engine__launch__zzprivate_resident);
    engine__launch__zzprivate_resident        = 0;
    engine__launch__zzprivate_resident_starts = 0;
    engine__launch__zzprivate_resident_count  = 0;
    return true;
}

#define ENGINE__LAUNCH_RESIDENT(run, n, args, bytes)                                                      \
    engine__launch__start_resident((unsigned int)(n), (run), (args), (bytes))

#endif /* SILVANN__ENGINE_LAUNCH_CUH */
