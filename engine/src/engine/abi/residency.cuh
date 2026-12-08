#ifndef SILVANN__ENGINE_ABI_RESIDENCY_CUH
#define SILVANN__ENGINE_ABI_RESIDENCY_CUH

/* ══ RESIDENT — THE WORKERS UP FROM THE BOOT TO THE SHUTDOWN, AND SCHEDULING FROM OUTSIDE ═══════════════
 * ⚖ 2026-11-04 the resident machine: the boot ends with every worker in its waiting loop, and the shutdown stands them
 * down. Between the two the host has a slot of its own (▶ `ENGINE__MACHINE__AS_THE_HOST`): it builds as the host, and every
 * program it runs — `execute`, `eval`, `run_grid`, `dispatch` — is a request on a worker's queue into an answer it
 * makes and reads (▶ `engine/abi/running.cuh`). The three doors at the foot are that vocabulary bare.
 * ⛳ NO WORKER IS SPECIAL: worker zero parks like the rest, and takes the host's work off its queue as the others do. */

/* ⛳ IT ARMS AND FLUSHES AROUND A CALL THAT ALREADY DOES BOTH PER COMPUTATION, and that is not
 * redundant: a worker whose base could not be found never enters the loop at all, and a worker that
 * returns without flushing leaves a watermark for the next launch to carve from. The pairing is owed by
 * the entry a launch runs, so that is where it is written. */
static __global__ ENGINE__BOOT__BLOCK void engine__machine__reside_body(unsigned int* stop) {
    sys__heap__forget_base();
    const uint32_t me = (uint32_t)sys__silicon__worker_id();
    engine__opcodes__await_instructions(engine__machine__zzpackage_base(me), me, stop);
    sys__heap__stop_carving();
}

/* The entry a launch of more than one worker starts it through. */
typedef struct {
    unsigned int* stop;
} engine__machine__reside_body__args;
static void engine__machine__reside_body__run(const void* at) {
    const engine__machine__reside_body__args* a = (const engine__machine__reside_body__args*)at;
    engine__machine__reside_body(a->stop);
}

/* ── LOOKING INSIDE IS sys's ─────────────────────────────────────────────────────────────────────────
 * ⚖ *"the looking inside do feel like they are sys"*: a node by address, an offset as an address, where a
 * worker's base is, the allocator's counters and the fault channel are `sys`'s C interface
 * (`packages/sys/contracts/abi/cpu.cuh`), and bytes in a buffer are nn's (`nn/contracts/abi/cpu.cuh`).
 * A caller reads a worker's base with `sys_abi_peek` at the address `sys_abi_base_address` answers. */


/* ── STAYING UP ──────────────────────────────────────────────────────────────────────────────────────
 * Start a thread per worker into its waiting loop and DO NOT join them — the boot's last act (▶ `engine_abi__machine__boot_with`).
 * ⛔ THERE IS NO BOUND ON THE LAUNCH AND THERE MUST NOT BE ONE: it lasts the machine's life, and the shutdown stands
 *   it down (`engine__machine__zzpackage_stand_down`). The stop word is read without being written, which is what makes the
 *   shutdown's write to it stick; a waiter that swapped would overwrite it and the engine would be unstoppable,
 *   intermittently. */
static bool engine__machine__zzpackage_reside(void) {
    if (!engine__machine__zzpackage_free_to_launch()) return false;
    if (!sys__memory__allocate(engine__machine__zzpackage_state.family,
                                 (void**)&engine__machine__zzpackage_stop, sizeof(unsigned int)) ||
        !sys__memory__zero(engine__machine__zzpackage_state.family, engine__machine__zzpackage_stop, sizeof(unsigned int))) {
        sys__memory__free(engine__machine__zzpackage_state.family, engine__machine__zzpackage_stop);
        engine__machine__zzpackage_stop = 0;
        return false;
    }
    /* ⛳ CLEARED BEFORE THE WORKERS START, and starting a thread orders everything written before it
     * ahead of what the thread reads, so no worker can read a stop word that says stop before anybody has
     * said it. */
    const engine__machine__reside_body__args args = { engine__machine__zzpackage_stop };
    if (!ENGINE__LAUNCH_RESIDENT(engine__machine__reside_body__run, engine__machine__zzpackage_state.workers, &args, sizeof args)) {
        sys__memory__free(engine__machine__zzpackage_state.family, engine__machine__zzpackage_stop);
        engine__machine__zzpackage_stop = 0;
        return false;
    }
    engine__machine__zzpackage_resident = 1;
    return true;
}

extern "C" {

/* ── SCHEDULING FROM OUTSIDE THE WORKERS ─────────────────────────────────────────────────────────────
 * Three doors, and between them they are the whole of what the host does to a worker that is already
 * running: queue work on it into an answer, ask whether the value is there, and read it. They are a program's
 * `(sys__scheduler__add …)`, `(sys__answer__ready …)` and `(sys__answer__wait …)` from the slot past the workers
 * (▶ `ENGINE__MACHINE__AS_THE_HOST`):
 * `place` makes the answer and hands it back, and any number of threads may each wait on their own, whichever worker
 * computes it — a computation whose steps continue on other workers (`sys__scheduler__continue`) fills it once. A
 * worker runs the host's work as it runs any worker's: off its own queue when it is idle, and nothing outside it
 * touches its base.
 *
 * ⭐ `place` TAKES A WORKER NUMBER, as a program's verbs do, and works whatever another thread is running. Work queued
 *   on a worker that is running a program waits until that worker parks.
 * ⛳ `place` TAKES HOLDS OF ITS OWN on both operands, as a program's request does, so the caller keeps its own; the
 *   answer it hands back is the caller's to release (`engine_abi__heap_object__release`) once it has read it.
 * ⛳ `take` LENDS THE VALUE AS `sys__answer__wait` DOES — the answer keeps it, so a second read gets the same — and hands over a
 *   hold of its own: a reference answered is the caller's to release. */
unsigned long long engine_abi__program__place(unsigned int worker, unsigned long long bindings, unsigned long long program) {
    if (!engine__machine__zzpackage_live() || worker >= engine__machine__zzpackage_state.workers) return 0ull;
    if (bindings == 0ull || program == 0ull) return 0ull;
    uint64_t answer = 0ull;
    ENGINE__MACHINE__AS_THE_HOST(answer = sys__answer__create();
                          if (answer != 0ull && !sys__scheduler__add(worker, bindings, program, answer)) {
                              (void)sys__heap_object__release(answer);
                              answer = 0ull;
                          });
    return answer;
}

/* Whether `answer`'s value is there, reading its state and nothing else. Answers 0 for no machine or no answer. */
int engine_abi__answer__poll(unsigned long long answer, int* ready) {
    if (ready) *ready = 0;
    if (!engine__machine__zzpackage_up() || !sys__answer__is(answer)) return 0;
    if (ready) *ready = sys__answer__state(answer) == SYS__ANSWER__READY ? 1 : 0;
    return 1;
}

/* `answer`'s value: its kind and its word, the value's hold the caller's. Answers 0, reading nothing, while it is not
 * there. An error is a value, as a program's `sys__answer__wait` is handed one. */
int engine_abi__answer__take(unsigned long long answer, unsigned int* dtype, unsigned long long* value) {
    if (dtype) *dtype = (unsigned int)SYS__KIND__VALUE_NULL;
    if (value) *value = 0ull;
    if (!engine__machine__zzpackage_up() || !sys__answer__is(answer)) return 0;
    if (sys__answer__state(answer) != SYS__ANSWER__READY) return 0;
    sys__heap_node got = sys__heap_node__nothing();
    ENGINE__MACHINE__AS_THE_HOST(got = sys__answer__read(answer));
    if (dtype) *dtype = (unsigned int)got.dtype;
    if (value) *value = got.args[0];
    return 1;
}

/* ── A PROCESS FOR THE HOST'S WORK (NN-160, ▶ sys's "A PROCESS FOR THE HOST") ────────────────────────────────────────
 * `process_new` a new process, from the counter every process is made from; `process_as` this thread's requests made as
 * process `pid` from here on — `place`'s and every door's that queues — inherited by what they ask and go on as (0: each
 * its own, as before), answering the one they were made as; `process_kill` it killed as `(sys__scheduler__kill pid)`
 * kills it, answering how many of its requests it took off the queues; `process_stop` it asked to stop at the token it is
 * on, which its program reads. */
unsigned long long engine_abi__process__new(void) { return sys__scheduler__process_new(); }

unsigned long long engine_abi__process__as(unsigned long long pid) { return sys__scheduler__process_as(pid); }

unsigned long long engine_abi__process__kill(unsigned long long pid) {
    if (!engine__machine__zzpackage_live()) return 0ull;
    uint64_t taken = 0ull;
    ENGINE__MACHINE__AS_THE_HOST(taken = sys__scheduler__kill(pid));
    return taken;
}

int engine_abi__process__stop(unsigned long long pid) { return sys__scheduler__stop(pid) ? 1 : 0; }

}  /* extern "C" */

#endif /* SILVANN__ENGINE_ABI_RESIDENCY_CUH */
