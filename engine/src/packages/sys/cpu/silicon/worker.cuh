#ifndef SILVANN__PACKAGES_SYS_CPU_SILICON_WORKER_CUH
#define SILVANN__PACKAGES_SYS_CPU_SILICON_WORKER_CUH
#include "silicon__header.cuh"   /* the contract these primitives answer */
/* ══ WHO AM I, AND HOW MANY OF US — ON A CPU ═════════════════════════════════════════════════════════
 *
 * ⚖ On what a worker is when the evaluator runs on the CPU: *"… ONE THREAD PER GPU AND ONE FOR THE
 * ORCHESTRATOR AT ID 0, if we want to do tensor parallelism."*
 *
 * ⇒ ⭐ SO A WORKER ON THE HOST IS AN EVALUATOR THREAD — on the card it was a thread block — AND ITS ID IS ITS
 * NUMBER: `sys__computing_base__get(id)`, the claim protocol and the compute verbs all mean "the one worker
 * with this number", and the worker it acts as is `sys__silicon__worker` below.
 *
 * ⛔⛔ AND IT IS A THREAD-LOCAL THAT THE EVALUATOR SETS, NOT A HARDCODED ZERO. `test/src_host_shim.cuh`
 * answers `0` and `1` because a single-threaded harness has exactly one worker and no way to be wrong.
 * A shipping host evaluator has several, and an id that is always 0 would make every thread claim the
 * SAME computing base — which the claim protocol would then serialise perfectly and silently, turning
 * four GPUs into one. ⇒ ★★ THE STAND-IN THAT CANNOT BE WRONG IN A TEST IS EXACTLY THE ONE THAT IS
 * ALWAYS WRONG IN PRODUCTION.
 *
 * ⛳ THE DEFAULTS ARE THE HARNESS'S — id 0, count 1 — so a single-threaded caller that never sets them
 * behaves exactly as the harness does, and the host suite's checks mean what they say. */

#ifndef SYS__SILICON__HOST_MAX_THREADS
#define SYS__SILICON__HOST_MAX_THREADS 64u
#endif

/* ⛳ `__thread` RATHER THAN `thread_local`: this file is included by code the C-subset gate holds to C,
 * and `__thread` is what both front ends have. ▶ `src_c_subset_gate`. */
static __thread unsigned int sys__silicon__zzprivate_worker_id = 0u;
static unsigned int          sys__silicon__zzprivate_launch_width = 1u;

static inline unsigned int sys__silicon__worker_id(void) {
    return sys__silicon__zzprivate_worker_id;
}

static inline unsigned int sys__silicon__launch_width(void) {
    return sys__silicon__zzprivate_launch_width;
}

/* ── THE TWO DOORS THE EVALUATOR USES TO STAND ITS THREADS UP ──────────────────────────────────────
 * ⛳ THEY ARE NOT PART OF THE SEAM'S DECLARED TEN, and deliberately so: a card has no equivalent —
 * `blockIdx.x` is given to a kernel, it is never assigned. So these are the HOST backend's own, and a
 * caller that reaches for them is a caller that only compiles on the host, which is the honest signal. */
static inline void sys__silicon__host_become_worker(unsigned int id) {
    sys__silicon__zzprivate_worker_id = id;
}
static inline void sys__silicon__host_set_launch_width(unsigned int n) {
    sys__silicon__zzprivate_launch_width = (n == 0u) ? 1u : n;
}

/* ══ ⭐⭐ WHICH WORKER THE CALLER IS — ⚖ *"every worker has an id that corresponds to its array index in the
 * computing_base assigned at boot time"* · *"go ahead with the multithreading"* · 2026-12-04 *"a worker is the
 * combination of a computing unit, its computing base and the evaluator that uses both"* ═══════════════════
 * A worker is a computing unit — a device a family drives, a card or the CPU, with its own package rooms, hatch and
 * settings — its computing base, and the evaluator thread that uses both: the machine starts one evaluator a worker,
 * so a program puts work on a device by computing onto its worker.
 * ⛳ AN EVALUATOR MAY ACT AS ANOTHER WORKER FOR A WHILE — the boot stands every worker's packages up from worker
 *   zero's thread — and `act_as` says which until it is told `-1`, back to its own; its computing base stays its own. */
static unsigned int          sys__silicon__zzprivate_worker_count = 1u;
static __thread int          sys__silicon__zzprivate_acting_as = -1;

static inline unsigned int sys__silicon__worker_count(void) { return sys__silicon__zzprivate_worker_count; }
static inline unsigned int sys__silicon__worker(void) {
    if (sys__silicon__zzprivate_acting_as >= 0) return (unsigned int)sys__silicon__zzprivate_acting_as;
    return sys__silicon__zzprivate_worker_id;
}
static inline void sys__silicon__host_set_worker_count(unsigned int n) {
    sys__silicon__zzprivate_worker_count = (n == 0u) ? 1u : (n > SYS__SILICON__WORKERS_MAX ? SYS__SILICON__WORKERS_MAX : n);
}
static inline void sys__silicon__host_act_as(int worker) { sys__silicon__zzprivate_acting_as = worker; }
/* whom this evaluator acts as now, `-1` for its own worker — so a caller that acts as another can put it back */
static inline int sys__silicon__host_acting_as(void) { return sys__silicon__zzprivate_acting_as; }

#endif /* SILVANN__PACKAGES_SYS_CPU_SILICON_WORKER_CUH */
