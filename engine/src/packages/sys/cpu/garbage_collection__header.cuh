#ifndef SILVANN__PACKAGES_SYS_CPU_GARBAGE_COLLECTION__HEADER_CUH
#define SILVANN__PACKAGES_SYS_CPU_GARBAGE_COLLECTION__HEADER_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../contracts/objects/garbage_collection.cuh" /* the mode's fault word */
#include "../contracts/objects/verb_abi.cuh"           /* a call's context: its queued word and its deferral list */

/* ══ THE MANUAL MODE — A TEARDOWN WAITS UNTIL THE PROGRAM COLLECTS ═══════════════════════════════════
 *
 * ⚖ ARCHITECT 2026-11-03: *"manual garbage collection should be a thing and it would make this language a
 * lot closer to zig/lua"* (NN-151) · *"we should set it to be so as a command rather than a variable, as
 * otherwise every binding gets a diversion path ... it is the responsibility of the programmer to turn
 * its config off"*.
 *
 * The counts still decide WHAT is dead; the mode decides WHEN it is taken apart. A release that takes an
 * object's count to zero ordinarily takes it apart at once (`sys__heap_object__release`). While the thread
 * is in the manual mode, the object waits on the thread's worklist instead, the worklist holding it, and
 * what it holds waits with it:
 *
 *     (sys__garbage_collection__manual #t)    on, from here; it answers the mode it replaced
 *     (sys__garbage_collection__manual #f)    off, and what waits is taken apart now
 *     (sys__garbage_collection__collect)      everything waiting is taken apart now; it answers #t
 *
 * so a program scopes it by hand:
 *
 *     (let ((was (sys__garbage_collection__manual #t))) … (sys__garbage_collection__manual was))
 *
 * WHOSE IT IS. The thread's, set by the verb alone: it stays on across evaluations until the program turns
 * it off, a computation the thread runs for another worker included. One handed to another thread
 * (`sys__scheduler__add`) runs in that thread's mode.
 * WHAT ENDS THE WAIT. A collect, turning the mode off, and an evaluation's end — a nested one's too:
 * nothing waits past an evaluation, so a thread's end (▶ the worklist a thread keeps, `heap_object__impl.cuh`)
 * finds nothing waiting, and the mode staying on costs the next evaluation nothing it did not ask for.
 * WHAT ENDS THE MODE. The verb, and the heap: the mode remembers the publish it was turned on under, and a
 * heap published again — a reset — is a heap that never turned it on.
 * THE CARD PART (v4 part 3, M4; ⚖ 2026-12-23 *"you can start the manual gc, do your gpu stuff, release memory once it is
 * convenient and then either turn it back on or just run the whole program in manual gc mode"*). A card launches
 * asynchronously, so the teardown of a card's region, or of a host region registered with a card, waits on the thread's
 * worklist under the step its card marked at the teardown (▶ `region.cuh`, "A CARD LAUNCHES ASYNCHRONOUSLY") — in either
 * mode, since the memory must outlive what the card has queued over it whatever the mode. A collect, the mode turned off,
 * an evaluation's end and a thread's end finish it after its step; the budget's asks (available, a reservation, a
 * registration) finish what the card has passed without waiting, and a reservation that does not fit waits for the
 * oldest step. The mode decides when everything else is taken apart: in the manual mode the region waits with the rest
 * until it is collected, and its teardown then waits on the card part. So a program can turn the manual mode on, queue
 * its card's work and let go of what it used, and collect when it is convenient.
 * WHAT IT COSTS. Off: a thread's flag read in each release that reaches zero, and a collect as an
 * evaluation ends that finds nothing. On: a waiting object keeps its room, and its heap chunk off the free
 * stack, until it is collected. A release in the mode that finds no room on the worklist takes the object
 * apart at once, as it would off.
 * ══════════════════════════════════════════════════════════════════════════════════════════════════ */

/* Whether this thread's teardowns wait — what a release that reaches zero asks. */
static __device__ inline bool sys__garbage_collection__zzpackage_manual(void);

/* The mode set: `on` or off, answering the mode it replaced. Turning it off collects. The verb's body. */
static __device__ inline bool sys__garbage_collection__manual(bool on);

/* Everything waiting on this thread's worklist, taken apart now. The verb's body, and what turning the
 * mode off and an evaluation's end call. */
static __device__ inline void sys__garbage_collection__collect(void);

/* An evaluation ending on this thread: what it left waiting is collected, and the mode is left as the
 * program left it. The evaluator's one call. */
static __device__ inline void sys__garbage_collection__zzengine_evaluation_ends(void);

/* The thread ending: out of the mode for good, and what waits taken apart — the worklist's let-go, before it
 * lets go of the worklist's own pieces, which in the mode would wait on a worklist made for them. */
static __device__ inline void sys__garbage_collection__zzpackage_thread_ends(void);

/* ══ `sys__release_defer` — AN ASYNCHRONOUS LAUNCH'S ARGUMENTS, RELEASED ONCE THE CARD IS PAST THEM ═════════════════
 * ⚖ 2026-12-24 the architect: *"have a sys__release__defer_add_to_queue verb that sends the sublist of the arguments (that
 * is a view over the main list) into a list that is the deferred_releases, done inside of the async c methods, and once
 * that is done we can call sys__release__defer_release_queue that can then be the one to release the last hold"* · *"this
 * can be done with gc as auto, since this is a milder version of GC on just a subset of values"* · *"like that canary call
 * that would write a value … maybe we can do it once per token"* (the names ⚖ 2026-12-24: the object `sys__release_defer`).
 * A card's verb returns once its launches are queued, so the holds its form had on its operands — and on its answer, a
 * result a program throws away — would otherwise go while the card still reads or writes them, and the last one could
 * give the memory under them back to a class or the budget, where the next taker writes over what the card is using.
 * WHICH CALLS DEFER — THE CALL DECIDES (⚖ 2026-12-24 *"for the async commands i would like to pass the release deferral
 * current list, so if it needs a later release it will place itself there, if it is synchronous it will not use it and if
 * it async but has no release deferral list it will wait synchronously until it is done"*). No verb is marked. The bridge
 * hands every call the worker's current list (`ctx->release_defer`) and its family's queued word (`ctx->queued`,
 * `sys__device__queued_word`), cleared for the call; the family's launch, fill and queued-copy primitives set the word
 * whenever they queue work on the card. After the call the bridge reads it and clears it: nothing queued — a processors'
 * family, which finishes its work before it returns, a view, a constant, a list's work — the form's holds go as they always
 * went; queued with a list, the form's references are MOVED (no hold taken or given) onto the thread's current list
 * (`sys__release_defer__add_to_queue`), and the call's own hold on its answer with them; queued with no list — a
 * form-writing entry, which writes its answer into the form itself — the call waits for its card before it returns. A call
 * inside a call puts the enclosing call's word back after it, so the enclosing call still sees its own launches. The
 * landing pad's chunks and the element cache's slots are byte ranges inside one object each, recycled by their own C:
 * their pad and cache are held, not their bytes.
 * WHAT RELEASES IT. `(sys__release_defer__release_queue)`, which a program calls once a token and once a prompt's chunk
 * (⚖ 2026-12-24: two slots a worker, the current list and one pending): it first releases the pending list — waiting, in a
 * loop that yields the thread, until the card has reached its step — then moves the current list into the pending slot
 * under one step newly marked on the card (`sys__step__mark`, the canary) and starts a fresh current list. The card is never
 * stopped: a list's holds go only once the card has passed every launch in it. A family with no steps (OpenCL 1.2's)
 * waits for its card at the cut instead. A list past SYS__RELEASE_DEFER__CUT_MOST references is cut without being asked.
 * BACK-PRESSURE. A buffer class that is empty, and a reservation the budget does not fit, release the pending list (or cut
 * the current one and release it) after its step, then ask again (`sys__release_defer__settle_oldest`).
 * WHOSE IT IS. The thread's, as the worklist is — a worker's verbs run on its thread — so it takes no lock; a heap published
 * again forgets it. The thread's end releases what it holds after its card. */

/* The calling thread's queued word for `family` — asked of the family once a thread — or null where the family queues
 * nothing on a card (the processors, the host, none bound). */
static __device__ inline uint32_t* sys__release_defer__zzpackage_queued_word(sys__silicon_family__id family);

/* The thread's current deferral list — the slot its stack is in — the list the bridge hands a call. */
static __device__ inline uint64_t* sys__release_defer__zzpackage_list(void);

/* A call starting: its queued word cleared; answers the enclosing call's value of it, for the call's end to put back. */
static __device__ inline uint32_t sys__release_defer__zzpackage_call_starts(uint32_t* queued);

/* A call ended (the bridge's, after the verb returned and before the form becomes its answer): where the call queued work
 * on its card, its form's references and `answer`'s hold are moved onto the list it was handed, or, handed none, the card
 * is waited for. The word gets the enclosing call's value back. Answers whether the answer's hold was moved (the bridge
 * then gives up nothing). */
static __device__ inline bool sys__release_defer__zzpackage_call_ends(const sys__engine__ctx* ctx, uint32_t enclosing,
                                                                      uint64_t form, const sys__heap_node* answer);

/* A form-writing entry's call, which is handed no list: its start, and its end, which waits for the card where it queued
 * work. */
static __device__ inline uint32_t sys__release_defer__zzpackage_form_starts(void);
static __device__ inline void sys__release_defer__zzpackage_form_ends(uint32_t enclosing);

/* The form's arguments, and `answer`'s hold where it carries one, moved onto the thread's current list. A call's end, where
 * it queued work and was handed the list. Answers whether the answer's hold was moved. */
static __device__ inline bool sys__release_defer__add_to_queue(uint64_t form, const sys__heap_node* answer);

/* The pending list released once the card has reached its step, then the current list cut into the pending slot under a
 * newly marked step. Answers how many references the cut took. The word's body. */
static __device__ inline uint64_t sys__release_defer__release_queue(void);

/* Back-pressure: the pending list released after its step — or, with none pending, the current one cut and released after
 * its step. True where anything was released. What an empty buffer class and a budget that does not fit ask before
 * refusing. */
static __device__ inline bool sys__release_defer__settle_oldest(void);

/* The thread ending: what it holds released after its card. */
static __device__ inline void sys__release_defer__zzpackage_thread_ends(void);


#endif /* SILVANN__PACKAGES_SYS_CPU_GARBAGE_COLLECTION__HEADER_CUH */
