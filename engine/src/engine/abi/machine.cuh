#ifndef SILVANN__ENGINE_ABI_MACHINE_CUH
#define SILVANN__ENGINE_ABI_MACHINE_CUH

/* ══ THE MACHINE — STANDING IT UP AND TAKING IT DOWN ══════════════════════════════════════════════════
 * The one machine and the scratch its answers come back through, the resident flag, the package
 * rooms and the program that stands the packages up; and the doors that boot, shut down, report a
 * boot's status and its geometry. Everything else in `abi/` is written against what this file defines. */

/* ── THE ONE MACHINE, AND THE SCRATCH EVERY ANSWER COMES BACK THROUGH ────────────────────────────────
 * A launch of several workers answers from a thread that is not the caller's, so its answer is written
 * to a node the machine owns and read back once the workers are joined. One node serves every such door:
 * each joins its workers before it reads, and none is called while another is running. A node is the
 * widest thing ever written there, so a node is what it is. A door on one worker answers into its own
 * locals and needs none of this. */
/* ⛳ ZERO-INITIALISED BY EMPTY BRACES RATHER THAN BY POSITION, because a positional list is a second
 * statement of how many fields the handle has — and when one left, this was the only place that still
 * believed the old count. The compiler caught it, which is the good case; a shorter list would have
 * been accepted in silence. Empty braces name no field and state no count, so there is nothing here
 * that can fall behind the handle. */
static engine__machine   engine__machine__zzpackage_state = {};
/* The family the next boot places the worker and the package rooms on, by choice; `SYS__SILICON_FAMILY__NONE`
 * leaves it to the first family offered, which is the host's — it is compiled in and offers itself before
 * a wheel can offer one it loaded. ▶ `engine_abi__silicon__choose`. */
static sys__silicon_family__id engine__machine__zzpackage_silicon_family_wanted = SYS__SILICON_FAMILY__NONE;
/* ⭐ THE WORKER'S SILICON, WHICH IS NOT THE MACHINE'S. The machine — heap,
 * counters, fault channel, every buffer the evaluator reads — is the HOST's, because the evaluator runs
 * there and dereferences them; the packages' rooms and the verbs' doors are on the silicon chosen here,
 * device 0 of it. The fault word the verbs launch with is
 * on the worker's device, taken at the boot and given back at shutdown. */
static sys__silicon_family__id engine__machine__zzpackage_worker_silicon_family = SYS__SILICON_FAMILY__NONE;   /* worker 0's */

/* ⭐⭐ AND THE WORKERS — ⚖ *"go ahead with the multithreading"* · *"a disjointed setup with one card holding the kv
 * cache, another one doing the fixed compute and the cpu doing the sparse experts"*. A worker is a computing
 * unit — one device of one family, a card or the CPU — its computing base and its evaluator (`sys__silicon__worker`). Each has its own
 * fault word, its own heap view, and its own package rooms, taken by each package's host init from that
 * worker's own settings. With none chosen a boot has one: the chosen family's device 0, as before. */
typedef struct {
    sys__silicon_family__id family;
    uint32_t                device;
    uint32_t*               fault_word;   /* what the worker's doors flag an overflow in */
    void*                   heap_card;    /* the heap in the worker's view, or 0 when it could not register it */
} engine__worker;
static engine__worker        engine__machine__zzpackage_workers[SYS__SILICON__WORKERS_MAX];
static unsigned int            engine__machine__zzpackage_worker_count = 0u;              /* the booted machine's */
static sys__silicon_family__id engine__machine__zzpackage_wanted_family[SYS__SILICON__WORKERS_MAX];
static uint32_t                engine__machine__zzpackage_wanted_device[SYS__SILICON__WORKERS_MAX];
static unsigned int            engine__machine__zzpackage_wanted_count = 0u;              /* 0: one worker, chosen as before */
/* ⛳ THE WORKER THAT REFUSED THE LAST BOOT — its packages' host inits or its fault word, the room on its own device — with
 *   its family and device, or -1 when none did: the heap and the channel are the machine's, and a refusal there names no
 *   worker. A caller says from it whose memory refused the pool: a card's, or a processor's (▶ `engine_abi__machine__refused_worker`). */
static int                     engine__machine__zzprivate_refused_worker = -1;
static sys__silicon_family__id engine__machine__zzprivate_refused_family = SYS__SILICON_FAMILY__NONE;
static uint32_t                engine__machine__zzprivate_refused_device = 0u;
static sys__heap_node*  engine__machine__zzpackage_answer  = 0;

/* ── THE WAY IN WHILE SOMETHING IS ALREADY RUNNING ───────────────────────────────────────────────────
 * While workers are working, a door that would run work of its own is refused (below), so talking to
 * them needs a path that runs nothing: the side channel, whose writes are fenced release and whose reads
 * are fenced acquire, so a worker that sees a status sees the words sent before it. ▶
 * `silicon_families/host/sys.cuh`. The landing room is the node those words are staged in on the way out.
 * On the host `sys__device__completed()` answers true having done nothing, because everything asked
 * for has finished by the time the asking returns.
 * ⛳ THEY ARE HELD WITH THE MACHINE AND NOT TAKEN PER CALL, unlike the two words a dispatch borrows. A
 * channel is a property of being up rather than of one question, and a door used while workers are
 * working then allocates nothing. */
static void*           engine__machine__zzpackage_channel = 0;
static sys__heap_node* engine__machine__zzpackage_landing = 0;

/* ── AND WHETHER THE WORKERS ARE RESIDENT ─────────────────────────────────────────────────────────────
 * ⭐⭐ THEY ARE FROM THE END OF THE BOOT TO THE SHUTDOWN (⚖ 2026-11-04, the resident machine), every worker
 *   in its waiting loop. So no door runs work as a worker: a door builds as the host, a caller of its own beside
 *   them (▶ `ENGINE__MACHINE__AS_THE_HOST`), and runs a program by queueing it on a worker (▶ `abi/running.cuh`). The
 *   flag says the workers are out there, which the shutdown's stand-down reads before it gives the pool back. */
static int             engine__machine__zzpackage_resident = 0;
static unsigned int*   engine__machine__zzpackage_stop     = 0;

static inline bool engine__machine__zzpackage_up(void) {
    return engine__machine__zzpackage_state.heap != 0 && engine__machine__zzpackage_answer != 0
        && engine__machine__zzpackage_channel != 0     && engine__machine__zzpackage_landing != 0;
}

/* ⛔ AND A PANICKED MACHINE IS NOT FREE TO LAUNCH ANYTHING: an evaluation stopped where it stood and left
 * the heap holding what it abandoned, so every door that runs or builds refuses until a shutdown and a boot
 * publish the heap again (▶ `engine__eval`'s "A STOP IS A PANIC"). The shutdown is not gated, and `engine_abi__machine__panic`
 * says which word it was. */
static inline bool engine__machine__zzpackage_free_to_launch(void) {
    return engine__machine__zzpackage_up() && engine__machine__zzpackage_resident == 0 && engine__eval__panicked() == 0u;
}

/* ⭐⭐ WHETHER A DOOR MAY BUILD OR RUN: the machine up, its workers resident and nothing panicked. ⚖ 2026-11-04 the
 * resident machine — the workers stay up from the end of the boot to the shutdown, so a door builds as the host (▶
 * `ENGINE__MACHINE__AS_THE_HOST`) and runs a program by queueing it on a worker and taking the answer. The launch guard above
 * is the boot's own, for the launches that stand the machine up before its workers reside. */
static inline bool engine__machine__zzpackage_live(void) {
    return engine__machine__zzpackage_up() && engine__machine__zzpackage_resident != 0 && engine__eval__panicked() == 0u;
}

/* The workers into their waiting loops, at the end of the boot (▶ `engine/abi/residency.cuh`). */
static bool engine__machine__zzpackage_reside(void);

/* Tell a resident launch to end, and wait for it. ⛔ IT IS A HELPER AND NOT ONE OF THE DOORS BECAUSE
 * SHUTTING THE ENGINE DOWN OWES THE SAME ACT: giving the pool back while its workers are still reading
 * out of it is not a leak, it is a worker walking freed memory. ⛳ AND IT REPORTS FAILURE BY CHANGING
 * NOTHING — if the word did not go, the launch is still out there and saying otherwise would leave the
 * caller believing it may take the memory back. */
static inline bool engine__machine__zzpackage_stand_down(void) {
    if (engine__machine__zzpackage_resident == 0) return true;
    /* The stop word goes out from the landing room, like every word the side channel sends; what it
     * holds between calls is nobody's. */
    *(unsigned int*)&engine__machine__zzpackage_landing->args[0] = 1u;
    if (!sys__side_channel__write(engine__machine__zzpackage_state.family, engine__machine__zzpackage_stop,
                                        &engine__machine__zzpackage_landing->args[0],
                                        sizeof(unsigned int), engine__machine__zzpackage_channel))
        return false;
    if (!sys__device__completed(engine__machine__zzpackage_state.family)) return false;
    sys__scheduler__zzengine_ring_all(engine__machine__zzpackage_state.workers);   /* a dozing worker wakes to read it */
    /* ⛳ THE WAIT IS THE JOIN. The stop word is written, so every worker leaves its park once it has
     * finished whatever it is running, and this returns when the last one has — as long as the longest
     * computation still in flight and not one instant longer. The stop word is given back only after,
     * because a worker still reading it would read freed memory. */
    if (!engine__launch__join_resident()) return false;
    sys__memory__free(engine__machine__zzpackage_state.family, engine__machine__zzpackage_stop);
    engine__machine__zzpackage_stop     = 0;
    engine__machine__zzpackage_resident = 0;
    return true;
}

/* ── THE WORK, ONE KERNEL PER VERB ───────────────────────────────────────────────────────────────────
 * ⛳ ONE KERNEL EACH RATHER THAN ONE KERNEL WITH A SELECTOR. A selector would be an interpreter living
 * inside the interface to the interpreter, and it would put a branch nobody asked for in front of every
 * call. A small entry point costs one name and reads as what it does, however many of them there are.
 *
 * ⛳ AND THE WORKER'S COMPUTING BASE IS FOUND THE WAY THE ALLOCATOR FINDS IT — by asking the register
 * where the bases are and adding the worker's own number. The engine holds no table of its own and never
 * the meaning of an offset; a copy of either here would be free to disagree with the one place it is
 * defined, and the register is now that place. */
/* ⛳ IT TAKES WHOSE RATHER THAN READING IT, and the reason is that asking for somebody else's is not an
 * exotic case: scheduling work onto a worker is done BY filling that worker's base, so a scheduler names a
 * base that is not its own every time it dispatches. A lookup that read the worker id for itself could
 * only ever answer one of them. */
static __device__ inline sys__heap_node* engine__machine__zzpackage_base(uint32_t whose) {
    const sys__heap_node where = sys__system_register__get(SYS__SYSTEM_REGISTER__COMPUTING_BASE_ARRAY);
    if (where.dtype != SYS__KIND__VALUE_INT || where.args[0] == 0ull) return (sys__heap_node*)0;
    const uint64_t at = sys__heap__object_full_address(where.args[0] + (uint64_t)whose)->args[0];
    return (at == 0ull) ? (sys__heap_node*)0 : sys__heap__object_full_address(at);
}

/* ── STANDING THE PACKAGES UP, WHICH IS A PROGRAM AND NOT A CALL SEQUENCE ────────────────────────────
 *
 * ⚖⚖ ARCHITECT: *"init therefore takes the init of all the packages and builds it as a lisp procedure
 * and executes it."* The boot stands the LANGUAGE up in C, because nothing can run before it; the
 * packages then stand themselves up in a machine that is already whole, which is what makes the ordering
 * theirs to decide rather than the roster's.
 *
 * ⭐⭐ AND THE LIST IS THE READINESS STATE. A call still in it has not run; one that has is gone. The
 * whole of the dependency question is answered by that, with no flag to publish and no flag to read —
 * the reasoning is in `packages/sys/cpu/package__header.cuh`, which is also where the three operations an
 * init is written out of live.
 *
 * ⛳ IT IS HERE RATHER THAN IN `boot.cuh` FOR ONE CONCRETE REASON: evaluating needs a computing base, and
 * the accessor for one is in this file. `boot.cuh` is read before it and the package's own accessor is
 * package-private, so the driver would have to duplicate the lookup to sit there — a second copy of an
 * address calculation, which is the kind of thing that is right until one of them moves.
 *
 * ⛳ THE FORM IS BUILT PER TURN. `(init <list>)` is made, evaluated and let go for each call, so the cell
 * naming the list is never stored INSIDE the list — a list holding a reference to itself is a count that
 * can never reach zero, and nothing here collects one.
 *
 * ⚠ THE BOUND IS NOT THE PROGRESS DETECTOR AND DOES NOT PRETEND TO BE. ⚖ The detector — a full pass that
 * completes no init — is DEFERRED by ruling, to be built when there are enough packages for a cycle to
 * exist. What is here is a plain ceiling on turns, so that a mistake in a deferral is a refusal naming
 * what was still pending rather than a boot that spins forever. Against `package_count` packages a
 * correct list finishes in exactly that many turns; the ceiling is far above any legitimate deferral
 * pattern and exists only to make the failure sayable. */
#define ENGINE__MACHINE__PACKAGE_INIT_TURNS  (64u * (uint32_t)package_count)

/* ── THE ROOM THE PACKAGES ASKED FOR ─────────────────────────────────────────────────────────────────
 * ⚖ RULED: *"make the allocator method an abi one, by looping through the packages and call their init
 * method… each init method has a reference to the file and can set up their own area."* So it is ONE
 * ALLOCATION PER PACKAGE, each taken by the package that wanted it in its host init, sized from the
 * config it was handed — a figure only knowable after reading the file — and the engine adds nothing up.
 * ⛳ WHAT THE ENGINE KEEPS IS A RECORD IT DOES NOT READ: one `sys__package_room` per package, written by
 * that package's host init and handed back to that package's teardown. The ABI never learns whose bytes
 * are whose. */
static sys__package_room engine__machine__zzprivate_rooms[SYS__SILICON__WORKERS_MAX][(size_t)package_count];
static unsigned int   engine__machine__zzprivate_rooms_taken[SYS__SILICON__WORKERS_MAX];   /* how many host inits SUCCEEDED, a worker */

/* Each package's host init for worker `w`, in roster order, over that worker's own config text. `taken` is
 * what the unwind walks back over, so it counts only the ones that answered true — a package that refused
 * took nothing and must not be torn down. */
#define ENGINE__MACHINE__HOST_INIT_ROW(ID, NAME, ...)                                                          \
    do { if (ok) {                                                                                      \
        ok = NAME##__package__host_init(wconfig, wconfig_length, &engine__machine__zzprivate_rooms[w][(ID)]);   \
        if (ok) engine__machine__zzprivate_rooms_taken[w] = (unsigned int)(ID) + 1u; } } while (0);

/* And the teardown, reached BY ID rather than by a reversed list — a macro cannot be expanded backwards,
 * and the unwind has to run in reverse over a count only known at runtime. ⛳ So the loop is ordinary C
 * over the ids and this switch is what turns one into the right package's verb. */
#define ENGINE__MACHINE__HOST_TEARDOWN_CASE(ID, NAME, ...)                                                     \
    case (ID): NAME##__package__host_teardown(&engine__machine__zzprivate_rooms[w][(ID)]); break;
static void engine__machine__zzprivate_give_rooms_back(void) {
    /* ⛳ THE LAST WORKER FIRST, AND EACH ON ITS OWN DEVICE: a room is given back where it was taken, so the
     *   device is bound before its packages tear down. Worker 0's is bound again last, the caller's. */
    for (int w = (int)SYS__SILICON__WORKERS_MAX - 1; w >= 0; --w) {
        engine__worker* me = &engine__machine__zzpackage_workers[w];
        if (engine__machine__zzprivate_rooms_taken[w] == 0u && me->fault_word == 0) continue;
        if (me->family != SYS__SILICON_FAMILY__NONE) (void)sys__device__bind(me->family, me->device);
        for (int id = (int)engine__machine__zzprivate_rooms_taken[w] - 1; id >= 0; --id) {
            switch (id) { PACKAGE_LIST(ENGINE__MACHINE__HOST_TEARDOWN_CASE) default: break; }
        }
        engine__machine__zzprivate_rooms_taken[w] = 0u;
        /* The worker's fault word is on the same device as its rooms and goes back with them, on every road
         * out — a refused boot as much as a shutdown — and its context stops naming a device it gave up. */
#ifndef SYS__ENGINE__ABI__CTX_PROVIDED   /* a harness that brings its own context binds it itself */
        sys__engine__ctx_bind((unsigned int)w, SYS__SILICON_FAMILY__NONE, 0u, 0);
#endif
        if (me->fault_word != 0) sys__memory__free(me->family, me->fault_word);
        me->fault_word = 0;
    }
    if (engine__machine__zzpackage_workers[0].family != SYS__SILICON_FAMILY__NONE)
        (void)sys__device__bind(engine__machine__zzpackage_workers[0].family, engine__machine__zzpackage_workers[0].device);
}
#undef ENGINE__MACHINE__HOST_TEARDOWN_CASE

/* What the stand-up is handed so it can fill the hatch: one slice per package, in roster order. ⛳ THE
 * HOST INITS HAVE THE ADDRESSES, AND THE HATCH IS FILLED BY WORKER ZERO INSIDE THE STAND-UP — after the
 * register exists and before the first init reads its room — so they cross as an argument of that launch
 * rather than being written from here, which is the same reason the settings text does. */
/* ⛳ THE LAYOUT IS `sys__package__zzengine_fill_hatch`'s TO STATE, because it is the reader — ▶
 * `SYS__PACKAGE__ROOM_SLICE`. Naming it again here would be a second writable copy of one fact. */


/* ⛔ THE BASE COLUMN IS NOT NAMED HERE, AND THAT IS A RULE RATHER THAN TIDINESS. A row carries a base
 * and the package is applied to it once, at the gather; an arm that reads the raw column is one edit away
 * from using an untagged id, which is how thirty-three opcodes once escaped their package. What this arm
 * wants is the TAGGED constant, which the row already carries as its own name. */
#define ENGINE__MACHINE__INIT_CALL(NAME)                                                                       \
    do { if (ok) { sys__heap_node call;                                                                 \
                   call.dtype = SYS__KIND__STANDARD; call.num_args = 0u;                                \
                   call.op_code = NAME; call.args[0] = 0ull;                                            \
                   ok = sys__sublist__append(list, &call); } } while (0);
#define ENGINE__MACHINE__INIT_GATHER(ID, NAME, ...)  NAME##__LANGUAGE_CONTRACT__VERBS(ENGINE__MACHINE__INIT_ROW, NAME)

/* Only the init verbs go in the list, and they are told apart by their spelling — the one column a row
 * carries that says what a word IS rather than what it does. A package publishing no init contributes
 * nothing here and is not in the list at all, which is the same thing as having already run. */
#define ENGINE__MACHINE__INIT_ROW(PKG, ZZBASE, SPELLING, APPLY, NAME, ...)                                     \
    if (engine__machine__zzprivate_is_init(SPELLING)) ENGINE__MACHINE__INIT_CALL(NAME)

static __device__ inline bool engine__machine__zzprivate_is_init(const char* spelling) {
    /* The suffix is `__package__init`, matched from the end so a package's own name never has to be
     * known here. Written out, because the C library has no one call for a suffix. */
    static const char suffix[] = "__package__init";
    uint32_t n = 0u, m = 0u;
    while (spelling[n] != '\0') ++n;
    while (suffix[m]   != '\0') ++m;
    if (n < m) return false;
    for (uint32_t i = 0u; i < m; ++i) if (spelling[n - m + i] != suffix[i]) return false;
    return true;
}

static __global__ ENGINE__BOOT__BLOCK void engine__machine__stand_up_packages_body(const uint64_t* slices,
                                                                    const unsigned char* settings_text,
                                                                    const uint64_t* settings_lengths,
                                                                    int* status) {
    if (sys__silicon__worker_id() != 0u) return;
    sys__heap__forget_base();

    /* ⛳ THE HATCH FIRST, AND BEFORE THE LIST IS EVEN BUILT. An init reads its own room, so the table has
     * to be standing and filled before the first one can run — and a package that finds nothing there
     * cannot tell "not handed out yet" from "not asked for", which is the one ambiguity this ordering
     * removes rather than documents.
     * ⛔ THE SLICES ARE READ, NOT COMPUTED. Each package took its OWN allocation in its host init, so there
     * is no common base to add offsets to — this copies what the host recorded into the entries. */
    sys__heap_node* here = engine__machine__zzpackage_base(0u);
    bool ok = (here != 0) && sys__package__zzengine_publish_hatch(package_count);
    /* ⭐ WHO GETS AN ENTRY AND HOW LONG IT IS ARE THE HATCH'S RULES, so the loop that applies them lives
     * with the hatch. What the engine contributes is the addresses and a worker to write them with — the
     * two things a package cannot do for itself. ⛳ AND THE RULE IS THEREFORE TESTABLE WITHOUT A BOOT. */

    /* ⭐⭐ AND EVERY WORKER'S, ONE AFTER ANOTHER, FROM THIS EVALUATOR ACTING AS EACH IN TURN — its device bound,
     *   its hatch filled from its own slices, its settings parsed from its own section, and every package's
     *   init run for it. The settings row is an array of them, standing before the first init reads one. */
    const uint64_t workers = (uint64_t)sys__silicon__worker_count();
    const uint64_t all_settings = ok ? sys__node_array__create(workers) : 0ull;
    ok = ok && all_settings != 0ull
            && sys__system_register__set(SYS__SYSTEM_REGISTER__SETTINGS, SYS__KIND__OBJECT_REFERENCE, all_settings);
    uint64_t text_at = 0ull;
    for (uint64_t w = 0ull; ok && w < workers; ++w) {
        sys__silicon__host_act_as((int)w);
        ok = sys__device__bind(engine__machine__zzpackage_workers[w].family, engine__machine__zzpackage_workers[w].device);
        if (ok) ok = sys__package__zzengine_fill_hatch(slices + w * (uint64_t)package_count * SYS__PACKAGE__ROOM_SLICE);
        const unsigned char* settings_here = settings_text + text_at;
        const uint64_t settings_length = settings_lengths[w];
        text_at += settings_length;

        /* ⭐⭐ AND THE SETTINGS, HERE, IN C, BEFORE THE LIST EXISTS. ⚖ THE CONSTRAINT IS ORDERING AND NOT
         * OWNERSHIP: *"i dont mind it can be the boot's c as well… as long as it happens before the other
         * opcodes. i said sys because the system register needs to be instantiated."*
         * ⇒ This is the only place that satisfies both ends. It runs AFTER the register exists — the hatch
         * above was just published through it — and BEFORE any init is evaluated; and it is HANDED THE TEXT
         * AS AN ARGUMENT, which is the one thing an init can never be, because a call with no arguments
         * cannot be given a string.
         * ⛳ NO CONFIG FILE STILL WRITES THE ROW, EMPTY, so an init has ONE failure mode — the key is not
         * there — instead of two. ⛳ AND THE FILE'S STRING IS RELEASED THE MOMENT THE PARSE ANSWERS: the keys
         * became hashes and the values their own strings, so nothing keeps a pointer into the text. */
        if (ok) {
            const uint64_t text = sys__string__create(settings_here, settings_length);
            ok = (text != 0ull);
            if (ok) {
                const uint64_t settings = sys__settings__from_string(text);
                (void)sys__heap_object__release(text);
                if (settings != 0ull) {
                    const sys__heap_node held = sys__heap_object__reference_to(settings);
                    ok = sys__node_array__set(all_settings, w, &held);
                    (void)sys__heap_object__release(settings);   /* the array of them holds it now, or nothing does */
                } else ok = false;
            }
        }

        const uint64_t list = ok ? sys__list__create() : 0ull;
        ok = ok && (list != 0ull);
        PACKAGE_LIST(ENGINE__MACHINE__INIT_GATHER)

        uint32_t turns = 0u;
        while (ok && sys__sublist__length(list) > 0ull) {
            if (++turns > ENGINE__MACHINE__PACKAGE_INIT_TURNS) { ok = false; break; }
            /* The head, and the form that calls it. Two cells: the verb the driver is about to run, and the
             * list it is being handed so it can ask what is still pending. */
            sys__heap_node cells[2];
            cells[0] = sys__sublist__nth(list, 0ull);
            /* ⛔⛔ QUOTED, AND IT IS NOT A STYLE CHOICE. The scan descends into any OBJECT_REFERENCE that
             * names a list and reduces it before applying the form around it — so handing the init list over
             * that way makes the evaluator EVALUATE THE LIST OF INITS as if it were a form, applying the
             * first call with the wrong arity. A quote is what says "this is the argument, not the next
             * thing to run", and it still carries its hold like any other reference. */
            cells[1].dtype = SYS__KIND__QUOTED_LIST; cells[1].num_args = 0u;
            cells[1].op_code = 0ull; cells[1].args[0] = list;
            const uint64_t form = sys__list__from_cells(cells, 2ull);
            if (form == 0ull) { ok = false; break; }
            /* ⛳ THE HEAD IS DROPPED BEFORE THE CALL RUNS, NOT AFTER, and the order is the correctness: a
             * deferral appends a copy of itself, so dropping afterwards would take the copy off again when
             * the list holds exactly one call. */
            (void)sys__sublist__discard(list, 0ull, 1ull);
            const sys__heap_node answer = engine__eval(0ull, form, here);
            /* ⛔⛔ A REFUSING INIT ANSWERS AN ERROR OBJECT, SO THAT IS THE SHAPE ASKED FOR. An init refuses the
             * way every verb does — `sys__package__refuses` leaves the form holding a REFERENCE to an error it
             * made — while an inline `VALUE_ERROR` is minted by the door that refuses a base before any program
             * runs (`engine__machine__zzprivate_run`), which this driver does not pass through. Both shapes are asked,
             * because both are what "an error" is in this tree; the object is the one a refusal here takes.
             * `MEASURED`, `nn`'s init made to refuse: a test of the inline shape alone let the boot
             * answer OK with the refusal's fault raised beside it, and the host harness reads the answer as an
             * `OBJECT_REFERENCE` naming an error whose code is the refusal's.
             * ⛳ THE ANSWER IS BORROWED FROM THE FORM, so it is read here, before the release below lets it go. */
            const bool refused = answer.dtype == SYS__KIND__VALUE_ERROR
                              || (answer.dtype == SYS__KIND__OBJECT_REFERENCE && sys__error__is(answer.args[0]));
            if (refused) ok = false;
            (void)sys__heap_object__release(form);
        }

        if (list != 0ull) (void)sys__heap_object__release(list);
    }   /* the worker */
    sys__silicon__host_act_as(-1);
    if (engine__machine__zzpackage_workers[0].family != SYS__SILICON_FAMILY__NONE)
        (void)sys__device__bind(engine__machine__zzpackage_workers[0].family, engine__machine__zzpackage_workers[0].device);
    if (!ok)
        (void)sys__silicon__cas_u32((unsigned int*)status, (unsigned int)ENGINE__BOOT__OK,
                                    (unsigned int)ENGINE__BOOT__PACKAGES_REFUSED);
    sys__heap__stop_carving();
}

/* The entry a launch of more than one worker starts it through. */
typedef struct {
    const uint64_t*      slices;
    const unsigned char* settings_text;
    const uint64_t*      settings_lengths;
    int*                 status;
} engine__machine__stand_up_packages_body__args;
static void engine__machine__stand_up_packages_body__run(const void* at) {
    const engine__machine__stand_up_packages_body__args* a = (const engine__machine__stand_up_packages_body__args*)at;
    engine__machine__stand_up_packages_body(a->slices, a->settings_text, a->settings_lengths, a->status);
}
#undef ENGINE__MACHINE__INIT_GATHER
#undef ENGINE__MACHINE__INIT_ROW
#undef ENGINE__MACHINE__INIT_CALL
#undef ENGINE__MACHINE__ROOM_ROW

/* ⭐⭐ THE HOST, A SLOT OF ITS OWN — ⚖ 2026-11-04 *"fixing the host doors"*. A door that puts work on a running worker or
 * reads its answer acts as the slot past the workers (`sys__computing_base__host`): its own base to carve from —
 * answers among what it carves — started at its first door. So it
 * runs sys's code beside the workers without being one of them — a grid's or a resident launch's — and the one way
 * work reaches a worker is its queue. The workers' count is left as it is: the doors run inside a launch.
 * ⛔ ONE THREAD AT A TIME acts as it — the host's lock, taken for the length of the door: a base is one carver's.
 * ⛔ SO THE WORK MUST NOT `return`, as on the machine above: the carve would stay armed and the lock held. */
static sys_os__lock engine__machine__zzprivate_host_lock = SYS_OS__LOCK_INIT;
static inline bool engine__machine__zzprivate_host_base(uint32_t host) {
    return sys__computing_base__get(host) != 0 || sys__heap__start_own_worker() != 0;
}
#define ENGINE__MACHINE__AS_THE_HOST(...)                                                                     \
    do {                                                                                               \
        sys_os__lock__take(&engine__machine__zzprivate_host_lock);                                            \
        const unsigned int eng_was_ = sys__silicon__worker_id();                                        \
        const uint32_t eng_host_ = sys__computing_base__host();                                        \
        sys__silicon__host_become_worker(eng_host_);                                                   \
        sys__heap__forget_base();                                                                      \
        if (eng_host_ != 0u && engine__machine__zzprivate_host_base(eng_host_)) { __VA_ARGS__; }             \
        sys__heap__stop_carving();                                                                     \
        sys__silicon__host_become_worker(eng_was_);                                                    \
        sys_os__lock__give(&engine__machine__zzprivate_host_lock);                                            \
    } while (0)

/* The answer a launch of several workers leaves in the machine's answer slot, once the work is done. */
static inline bool engine__machine__zzpackage_collect_answer(void* into, size_t bytes) {
    return sys__device__completed(engine__machine__zzpackage_state.family) &&
           sys__memory__read(engine__machine__zzpackage_state.family, into, engine__machine__zzpackage_answer, bytes);
}

/* ⭐ A WORKER'S OWN FILE: when the config has a `worker<w>_params{…}` section, the file its packages' host inits
 * read is `device_params{…}` holding that section — so a package sizes a worker's rooms from the worker's own
 * figures without knowing there are workers. Null for worker 0 and for one with no section of its own: it
 * reads the config as it is. The caller frees it. */
static char* engine__machine__zzprivate_worker_config(const char* config, uint64_t length, unsigned int w) {
    if (w == 0u || config == 0 || length == 0ull) return 0;
    char name[32];
    snprintf(name, sizeof name, "worker%u_params", w);
    const char* body = 0;
    uint64_t body_length = 0ull;
    if (sys__settings__host_section(config, length, name, &body, &body_length) != SYS__SETTINGS__READ_FOUND) return 0;
    char* own = (char*)malloc((size_t)body_length + 32u);
    if (own == 0) return 0;
    memcpy(own, "device_params{\n", 15u);
    memcpy(own + 15u, body, (size_t)body_length);
    memcpy(own + 15u + body_length, "\n}\n", 4u);
    own[19u + body_length] = '\0';
    return own;
}

/* The workers' sections into the stand-up's text, one after another. */
static bool engine__machine__zzprivate_write_sections(unsigned char* text, const char* const* sections, const uint64_t* lengths,
                                               unsigned int workers) {
    uint64_t at = 0ull;
    for (unsigned int w = 0u; w < workers; ++w) {
        if (lengths[w] != 0ull && !sys__memory__write(engine__machine__zzpackage_state.family, text + at, sections[w], (size_t)lengths[w]))
            return false;
        at += lengths[w];
    }
    return true;
}

extern "C" {

/* Named here because the boot calls it: a boot whose packages refuse takes the machine back down rather
 * than handing over one that is up by every check and missing what its packages were going to build. */
void engine_abi__machine__shutdown(void);

/* Stand the engine up. Every figure the caller may leave at zero for the boot to settle, and the answer
 * is why not, rather than merely no.
 *
 * ⭐ `config` IS THE WHOLE FILE — `boot_commands{…}` and `device_params{…}`, in the `key:value` lines the
 * machine reads. Null or empty is a complete answer: every package uses its own default and the
 * settings row holds an empty sealed dictionary, so an init has ONE failure mode rather than two.
 * ⛳ THE `device_params` SECTION IS SLICED RATHER THAN RENDERED — `sys__settings__from_string` is
 * handed the bytes a human wrote, so there is no serialiser anywhere that could disagree with a parser.
 * ⚖ THE ORDER, RULED: *"the boot setup does the various memory allocations and then starts the boot
 * process."* Each package's host init runs FIRST, before `engine__boot`, because what it takes is the room
 * the machine is about to be told about. */
int engine_abi__machine__boot_with(unsigned int chunks, unsigned int chunk_nodes,
                      const char* config, unsigned long long config_bytes) {
    if (engine__machine__zzpackage_up()) return ENGINE__BOOT__OK;   /* already up: asking twice is not an error */
    engine__machine__zzprivate_refused_worker = -1;

    const uint64_t config_length = (config == 0) ? 0ull : (uint64_t)config_bytes;

    /* ── ⓪ THE SILICON, BEFORE ANYTHING IS TAKEN ─────────────────────────────────────────────────────
     * The machine itself is always the host's; what is chosen is where the worker and the package rooms
     * go. Every room below names it, so it is settled first: the family chosen by name, or the first one
     * offered — the host's. A family not offered refuses the boot here, as itself, rather than surfacing
     * later as a device with no memory. */
    const sys__silicon_family__id chosen = (engine__machine__zzpackage_silicon_family_wanted != SYS__SILICON_FAMILY__NONE)
                                    ? engine__machine__zzpackage_silicon_family_wanted : sys__silicon_family__first();
    const sys__silicon_family__id family = SILICON_FAMILIES__HOST;     /* the machine: where the evaluator runs */
    if (sys__silicon_family__of(family) == 0 || sys__silicon_family__of(chosen) == 0) return ENGINE__BOOT__NO_SILICON;
    /* ⭐ THE WORKERS: the ones chosen, or one — the chosen family's device 0. */
    const unsigned int workers = engine__machine__zzpackage_wanted_count != 0u ? engine__machine__zzpackage_wanted_count : 1u;
    for (unsigned int w = 0u; w < SYS__SILICON__WORKERS_MAX; ++w) {
        engine__machine__zzpackage_workers[w].family = SYS__SILICON_FAMILY__NONE;
        engine__machine__zzpackage_workers[w].device = 0u;
        engine__machine__zzpackage_workers[w].fault_word = 0;
        engine__machine__zzpackage_workers[w].heap_card = 0;
        engine__machine__zzprivate_rooms_taken[w] = 0u;
    }
    for (unsigned int w = 0u; w < workers; ++w) {
        engine__worker* me = &engine__machine__zzpackage_workers[w];
        me->family = engine__machine__zzpackage_wanted_count != 0u ? engine__machine__zzpackage_wanted_family[w] : chosen;
        me->device = engine__machine__zzpackage_wanted_count != 0u ? engine__machine__zzpackage_wanted_device[w] : 0u;
        if (sys__silicon_family__of(me->family) == 0) return ENGINE__BOOT__NO_SILICON;
        for (uint64_t id = 0ull; id < (uint64_t)package_count; ++id) engine__machine__zzprivate_rooms[w][id].family = me->family;
    }
    engine__machine__zzpackage_worker_count = workers;
    sys__silicon__host_set_worker_count(workers);
    engine__launch__forget_workers();
    for (unsigned int w = 0u; w < workers; ++w)
        engine__launch__set_worker(w, engine__machine__zzpackage_workers[w].family, engine__machine__zzpackage_workers[w].device);
    engine__machine__zzpackage_worker_silicon_family = engine__machine__zzpackage_workers[0].family;

    /* ── ① THE HOST INITS, A WORKER AT A TIME AND IN ROSTER ORDER, EACH TAKING ITS OWN ─────────────────
     * ⛳ THE WORKER TAKES ITS DEVICE BEFORE ANYTHING IS ALLOCATED ON IT, because an allocation lands on
     *   whichever device is current. On the host device 0 is the process itself and binding it always
     *   succeeds; a loaded family with no such device refuses here, as the silicon.
     * ⛳ A WORKER'S SETTINGS ARE ITS OWN SECTION, `worker<w>_params{…}`, or `device_params{…}` when it has none
     *   — handed to its packages' host inits as a file whose `device_params` is that section.
     * ⛔ AND THE UNWIND IS WRITTEN WITH THEM RATHER THAN AFTER THEM: a loop turns ONE failure point into
     * N, so if package k refuses, packages 0..k-1 are already holding memory in a process that keeps
     * running. `rooms_taken` counts only the ones that answered true, and the give-back walks it back. */
    bool ok = true;
    for (unsigned int w = 0u; ok && w < workers; ++w) {
        engine__worker* me = &engine__machine__zzpackage_workers[w];
        if (!sys__device__bind(me->family, me->device)) { engine__machine__zzprivate_give_rooms_back(); return ENGINE__BOOT__NO_SILICON; }
        char* own = engine__machine__zzprivate_worker_config(config, config_length, w);
        const char* wconfig = own != 0 ? own : config;
        const uint64_t wconfig_length = own != 0 ? (uint64_t)strlen(own) : config_length;
        PACKAGE_LIST(ENGINE__MACHINE__HOST_INIT_ROW)
        free(own);
        /* ⭐ WHAT THE PACKAGES TOOK OF A CARD, CHARGED TO ITS BUDGET (v4 part 3, M4; ▶ sys's `cpu/region.cuh`): a region a
         *   program reserves after the boot is then bounded by what the card has left */
        if (ok) {
            uint64_t took = 0ull;
            for (unsigned int id = 0u; id < engine__machine__zzprivate_rooms_taken[w]; ++id) took += engine__machine__zzprivate_rooms[w][id].bytes;
            sys_base__memory__charge_boot(me->family, me->device, took);
        }
        /* The worker's fault word, on its own device: what every door accumulates an overflow into. */
        if (ok && (!sys__memory__allocate(me->family, (void**)&me->fault_word, sizeof(uint32_t))
                || !sys__memory__zero(me->family, me->fault_word, sizeof(uint32_t)))) ok = false;
        if (!ok) {
            engine__machine__zzprivate_refused_worker = (int)w;
            engine__machine__zzprivate_refused_family = me->family;
            engine__machine__zzprivate_refused_device = me->device;
        }
#ifndef SYS__ENGINE__ABI__CTX_PROVIDED
        if (ok) sys__engine__ctx_bind(w, me->family, me->device, me->fault_word);
#endif
    }
    if (!ok) {
        engine__machine__zzprivate_give_rooms_back();   /* gives the words back too, where they were taken */
        return ENGINE__BOOT__NO_MEMORY;
    }
    (void)sys__device__bind(engine__machine__zzpackage_workers[0].family, engine__machine__zzpackage_workers[0].device);

    /* ⭐ THE HEAP'S SIZE IS A `boot_commands` FIGURE TOO — `sys__alloc_size_mb:128` — and it is read HERE
     * rather than by `sys`'s host init, which is the one asymmetry in the loop and has a reason. The heap
     * is the allocation that exists BEFORE any package does: `engine__boot` takes it, the register and the
     * workers are carved out of it, and a package's host init runs before all of that. So `sys` cannot
     * take its own the way `nn` does — its memory IS the heap, and the engine takes it on sys's behalf.
     * ⛳ THE ARITHMETIC IS EXACT AND THAT IS WHY THE UNIT IS MEBIBYTES: a chunk is
     * `SYS__HEAP__CHUNK_NODES` × 64 bytes = 32 KiB exactly, so 128 MiB is 4,096 chunks and nothing rounds.
     * ⛔ AN EXPLICIT `chunks` ARGUMENT STILL WINS, because it is the more specific request — a caller that
     * named chunks asked for chunks, and a config is the answer for a caller that did not. */
    uint64_t heap_bytes = 0ull;
    const int heap_said = sys__settings__host_size(config, config_length, "boot_commands",
                                                   "sys__alloc_size_mb", &heap_bytes);
    if (heap_said == SYS__SETTINGS__READ_MALFORMED) {
        engine__machine__zzprivate_give_rooms_back();
        return ENGINE__BOOT__NO_MEMORY;
    }
    unsigned int want_chunks = chunks;
    if (heap_said == SYS__SETTINGS__READ_FOUND && chunks == 0u) {
        const uint64_t per_chunk = (uint64_t)SYS__HEAP__CHUNK_NODES * (uint64_t)sizeof(sys__heap_node);
        const uint64_t asked     = heap_bytes / per_chunk;
        if (asked == 0ull || asked > 0xFFFFFFFFull) {
            engine__machine__zzprivate_give_rooms_back();
            return ENGINE__BOOT__NO_MEMORY;
        }
        want_chunks = (unsigned int)asked;
    }

    engine__boot_request want;
    /* ⛳ AN EVALUATOR A WORKER: a program puts work on worker `w`'s computing unit by computing onto worker `w`. */
    want.workers = workers; want.chunks = want_chunks; want.chunk_nodes = chunk_nodes; want.family = family;
    if (!engine__boot(&want, &engine__machine__zzpackage_state)) {
        engine__machine__zzprivate_give_rooms_back();
        return engine__machine__zzpackage_state.status;
    }
    /* ⛳ THE CHANNEL IS PART OF BEING UP, SO A BOOT THAT CANNOT MAKE ONE REFUSED. Leaving it optional
     * would mean a machine that is up by every check and cannot be looked at while it works, and the
     * caller would find out at the one moment there is nothing to be done about it.
     * On the host both views of the landing room are the same bytes, so the second is not kept. */
    void* landing_card_view = 0;
    if (!sys__memory__allocate(engine__machine__zzpackage_state.family,
                                 (void**)&engine__machine__zzpackage_answer, sizeof(sys__heap_node))  ||
        !sys__side_channel__open(engine__machine__zzpackage_state.family,
                                      &engine__machine__zzpackage_channel)                            ||
        !sys__host_ram__allocate_mapped(engine__machine__zzpackage_state.family,
                                (void**)&engine__machine__zzpackage_landing, &landing_card_view,
                                sizeof(sys__heap_node))) {
        sys__memory__free(engine__machine__zzpackage_state.family, engine__machine__zzpackage_answer);
        sys__side_channel__close(engine__machine__zzpackage_state.family, engine__machine__zzpackage_channel);
        sys__host_ram__free(engine__machine__zzpackage_state.family, engine__machine__zzpackage_landing);
        engine__boot__release(&engine__machine__zzpackage_state);
        engine__machine__zzpackage_answer  = 0;
        engine__machine__zzpackage_channel = 0;
        engine__machine__zzpackage_landing = 0;
        engine__machine__zzprivate_give_rooms_back();   /* the packages' rooms were taken above, and go back too */
        return ENGINE__BOOT__NO_MEMORY;
    }

    /* ⭐ THE HEAP, WRITABLE BY THE WORKER'S CARD — so a kernel can put a value straight into a node a program
     *   made for it (`nn__vector__top_k`'s answer). A family that cannot register RAM it did not allocate
     *   answers no, and the machine is up all the same: the verb copies instead. */
    /* ⛳ EACH WORKER REGISTERS IT ON ITS OWN DEVICE; one that cannot — a second card of a family that already
     *   holds the range — keeps 0 and its verbs copy. */
    for (unsigned int w = 0u; w < workers; ++w) {
        engine__worker* me = &engine__machine__zzpackage_workers[w];
        me->heap_card = 0;
        if (!sys__device__bind(me->family, me->device)
         || !sys__host_ram__register(me->family, engine__machine__zzpackage_state.heap,
                                            (size_t)engine__machine__zzpackage_state.heap_bytes, &me->heap_card))
            me->heap_card = 0;
#ifndef SYS__ENGINE__ABI__CTX_PROVIDED
        sys__engine__ctx_heap(w, engine__machine__zzpackage_state.heap, (sys__heap_node*)me->heap_card,
                              engine__machine__zzpackage_state.heap_bytes / sizeof(sys__heap_node));
#endif
    }
    (void)sys__device__bind(engine__machine__zzpackage_workers[0].family, engine__machine__zzpackage_workers[0].device);

    /* ── AND THE PACKAGES LAST, BECAUSE THEY RUN AS A PROGRAM ────────────────────────────────────────
     * ⛳ EVERYTHING ABOVE HAD TO HAPPEN FIRST AND NOT BY PREFERENCE: this evaluates a list, so it needs a
     * heap, a register, a started worker with a computing base and an evaluator standing on all three.
     * That is exactly the state a package's init can therefore assume, which is what makes the ordering
     * question between packages theirs rather than the boot's. */
    int  packaged = ENGINE__BOOT__OK;
    int* reported = 0;
    /* What the stand-up is handed as arguments, because worker zero writes both into the machine before
     * the first init runs: the slices each host init took, and the settings text. */
    uint64_t* slices   = 0;
    unsigned char* text = 0;
    uint64_t here_slices[SYS__SILICON__WORKERS_MAX * (size_t)package_count * SYS__PACKAGE__ROOM_SLICE];
    for (uint64_t w = 0ull; w < (uint64_t)workers; ++w)
        for (uint64_t id = 0ull; id < (uint64_t)package_count; ++id) {
            const sys__package_room* r = &engine__machine__zzprivate_rooms[w][id];
            uint64_t* slice = &here_slices[(w * (uint64_t)package_count + id) * SYS__PACKAGE__ROOM_SLICE];
            slice[0] = (uint64_t)(uintptr_t)r->at;
            slice[1] = r->bytes;
            slice[2] = (uint64_t)(uintptr_t)r->ram_at;
            slice[3] = (uint64_t)(uintptr_t)r->ram_card_at;
            slice[4] = r->ram_bytes;
        }
    /* ⛳ EACH WORKER'S SECTION, SLICED RATHER THAN RENDERED — `worker<w>_params`, or `device_params` — one after
     * another, each its own length. A config with neither hands over nothing, which the parse answers with an
     * empty sealed dictionary — the no-config case. */
    const char* sections[SYS__SILICON__WORKERS_MAX];
    uint64_t    lengths[SYS__SILICON__WORKERS_MAX];
    uint64_t    device_length = 0ull;
    for (unsigned int w = 0u; w < workers; ++w) {
        sections[w] = 0; lengths[w] = 0ull;
        if (config_length == 0ull) continue;
        char own[32];
        snprintf(own, sizeof own, "worker%u_params", w);
        int found = w == 0u ? SYS__SETTINGS__READ_ABSENT
                            : sys__settings__host_section(config, config_length, own, &sections[w], &lengths[w]);
        if (found == SYS__SETTINGS__READ_ABSENT)
            found = sys__settings__host_section(config, config_length, "device_params", &sections[w], &lengths[w]);
        if (found == SYS__SETTINGS__READ_MALFORMED) {
            /* ⛔ A SECTION THAT OPENS AND NEVER CLOSES IS A FILE CUT SHORT, AND IT IS REFUSED RATHER THAN
             * READ AS ABSENT. Reading it as absent is what this did until a test caught it, and the cost
             * was the worst kind: every package quietly fell back to its default and the machine booted
             * at a size nobody asked for, with nothing anywhere saying so.
             * ⛳ AND THE MACHINE COMES DOWN WITH THE ROOMS: the heap, the answer slot, the channel and the
             *   landing are all up by now, and a machine left standing without its rooms would answer the
             *   next boot "already up". */
            engine__machine__zzprivate_give_rooms_back();
            engine_abi__machine__shutdown();
            return ENGINE__BOOT__NO_MEMORY;
        }
        if (found != SYS__SETTINGS__READ_FOUND) { sections[w] = 0; lengths[w] = 0ull; }
        device_length += lengths[w];
    }
    if (!sys__memory__allocate(engine__machine__zzpackage_state.family, (void**)&reported, sizeof(int)) ||
        !sys__memory__zero(engine__machine__zzpackage_state.family, reported, sizeof(int))) {
        packaged = ENGINE__BOOT__NO_MEMORY;
    } else if (!sys__memory__allocate(engine__machine__zzpackage_state.family, (void**)&slices, sizeof here_slices) ||
               !sys__memory__write(engine__machine__zzpackage_state.family, slices, here_slices, sizeof here_slices)) {
        packaged = ENGINE__BOOT__NO_MEMORY;
        sys__memory__free(engine__machine__zzpackage_state.family, slices); slices = 0;
        sys__memory__free(engine__machine__zzpackage_state.family, reported);
    } else if (device_length != 0ull &&
               (!sys__memory__allocate(engine__machine__zzpackage_state.family, (void**)&text, (size_t)device_length) ||
                !engine__machine__zzprivate_write_sections(text, sections, lengths, workers))) {
        packaged = ENGINE__BOOT__NO_MEMORY;
        sys__memory__free(engine__machine__zzpackage_state.family, text); text = 0;
        sys__memory__free(engine__machine__zzpackage_state.family, slices); slices = 0;
        sys__memory__free(engine__machine__zzpackage_state.family, reported);
    } else if (!engine__machine__zzpackage_free_to_launch()) {
        /* ⛳ NOTHING CAN BE RESIDENT HERE — this call is what built the machine — so the check is an
         * assertion rather than a wait. It is written anyway because every door that settles owes it, and
         * a door exempt by argument is a door the next reader has to re-derive the argument for. */
        packaged = ENGINE__BOOT__LAUNCH_FAILED;
        sys__memory__free(engine__machine__zzpackage_state.family, text); text = 0;
        sys__memory__free(engine__machine__zzpackage_state.family, slices); slices = 0;
        sys__memory__free(engine__machine__zzpackage_state.family, reported);
    } else {
        const engine__machine__stand_up_packages_body__args args = { slices, text, lengths, reported };
        ENGINE__LAUNCH_MANY(engine__machine__stand_up_packages_body__run, engine__machine__zzpackage_state.workers, &args);
        if (!sys__device__completed(engine__machine__zzpackage_state.family) ||
            !sys__memory__read(engine__machine__zzpackage_state.family, &packaged, reported, sizeof(int))) {
            packaged = ENGINE__BOOT__LAUNCH_FAILED;
        }
        /* ⛳ BOTH ARE THE CROSSING'S AND NOT THE MACHINE'S: the stand-up copied the slices into the hatch
         * and the text into a string, so neither is wanted once the launch has settled. */
        sys__memory__free(engine__machine__zzpackage_state.family, text); text = 0;
        sys__memory__free(engine__machine__zzpackage_state.family, slices); slices = 0;
        sys__memory__free(engine__machine__zzpackage_state.family, reported);
    }
    /* ⭐ AND THE WORKERS RESIDE, from here to the shutdown: every door after this one builds as the host and runs a
     * program on a worker's queue. */
    if (packaged == ENGINE__BOOT__OK && !engine__machine__zzpackage_reside()) packaged = ENGINE__BOOT__LAUNCH_FAILED;
    if (packaged != ENGINE__BOOT__OK) {
        engine__machine__zzprivate_give_rooms_back();
        /* A machine whose packages did not stand up is not a machine to hand back. It comes down the
         * same way a failed boot does, so a caller is never given one that is up by every check and
         * missing whatever its packages were going to build. */
        engine_abi__machine__shutdown();
        return packaged;
    }
    return ENGINE__BOOT__OK;
}

/* The door without a config, which is every caller that had one before this and a great many tests.
 * ⛳ IT IS NOT A DEFAULT ARGUMENT: this is an `extern "C"` surface, so a second entry point is what a
 * defaulted parameter would have to become anyway, and writing it out means the C ABI never changes
 * shape under a caller that was compiled against it. */
int engine_abi__machine__boot(unsigned int chunks, unsigned int chunk_nodes) {
    return engine_abi__machine__boot_with(chunks, chunk_nodes, 0, 0ull);
}

void engine_abi__machine__shutdown(void) {
    /* ⛔⛔ FIRST, AND EVERYTHING BELOW IS CONDITIONAL ON IT. Everything below hands the pool back, and a
     * resident launch is a thread per worker reading out of it — so a shutdown that went ahead anyway
     * would not leak, it would leave workers walking memory nobody owns.
     * ⛳ SO A FAILED STAND-DOWN RETURNS AND DOES NOTHING ELSE, which LEAKS, deliberately and in the safe
     * direction: the launch is still out there, the memory it reads is still its own, and a caller may
     * ask again. Leaking until the process ends costs nothing, because ending the process reclaims it. */
    if (!engine__machine__zzpackage_stand_down()) return;
    sys__silicon__host_act_as(-1);                 /* the caller is nobody's worker once there are none */
    sys__side_channel__close(engine__machine__zzpackage_state.family, engine__machine__zzpackage_channel);
    engine__machine__zzpackage_channel = 0;
    sys__host_ram__free(engine__machine__zzpackage_state.family, engine__machine__zzpackage_landing);
    /* ⭐ EACH PACKAGE GIVES BACK WHAT IT TOOK, in reverse. A dead process' memory comes back on its own,
     * so the crash path needs nothing — but a shutdown is not a death, and a caller that boots and shuts
     * down in a loop keeps whatever this does not give back. `MEASURED` with the heap on a
     * card: eleven boot/shutdown cycles stayed flat because this ran, where without it each would have
     * kept the engine's footprint. ▶ `measurements/2026-09-18_device_memory_on_process_death.md`. */
    engine__machine__zzprivate_give_rooms_back();
    engine__machine__zzpackage_landing = 0;
    sys__memory__free(engine__machine__zzpackage_state.family, engine__machine__zzpackage_answer);
    engine__machine__zzpackage_answer = 0;
    /* ⛳ EACH WORKER THAT REGISTERED THE HEAP UNREGISTERS IT, ON ITS OWN DEVICE */
    for (unsigned int w = 0u; w < engine__machine__zzpackage_worker_count; ++w) {
        engine__worker* me = &engine__machine__zzpackage_workers[w];
        if (me->heap_card != 0 && sys__device__bind(me->family, me->device))
            sys__host_ram__unregister(me->family, engine__machine__zzpackage_state.heap);
        me->heap_card = 0;
    }
    if (engine__machine__zzpackage_worker_count != 0u)
        (void)sys__device__bind(engine__machine__zzpackage_workers[0].family, engine__machine__zzpackage_workers[0].device);
#ifndef SYS__ENGINE__ABI__CTX_PROVIDED
    for (unsigned int w = 0u; w < SYS__SILICON__WORKERS_MAX; ++w) sys__engine__ctx_heap(w, 0, 0, 0ull);
#endif
    engine__boot__release(&engine__machine__zzpackage_state);
}

const char* engine_abi__machine__status_text(int status) { return engine__boot__why(status); }

/* The worker that refused the last boot: its family's spelling, with its number and device — or 0 when no worker did (the
 * boot was not refused, or the machine's own heap or channel was). */
const char* engine_abi__machine__refused_worker(int* worker, unsigned int* device) {
    if (engine__machine__zzprivate_refused_worker < 0) return 0;
    if (worker) *worker = engine__machine__zzprivate_refused_worker;
    if (device) *device = engine__machine__zzprivate_refused_device;
    return sys__silicon_family__spelling(engine__machine__zzprivate_refused_family);
}

/* The four-letter word the machine panicked with — an evaluator stop (▶ `engine__eval`'s "A STOP IS A PANIC") — or 0.
 * ⛳ NOT GATED, AND THAT IS ITS POINT: it is what a caller reads when every other door refuses, and the answer to
 * it is a shutdown and a boot. */
unsigned int engine_abi__machine__panic(void) { return engine__eval__panicked(); }

/* What the boot settled on, so a caller can report the machine it actually got rather than the one it
 * asked for. Zero WORKERS when nothing is up, and a machine that is up has at least one, so that is the
 * field the question is asked of.
 * ⛔ `chunk_nodes` IS NOT PART OF THAT ANSWER AND MUST NOT BE READ AS ONE. It is the compiled width,
 * which `engine__boot__release` leaves standing while it zeroes the two figures the boot settled — so a
 * caller testing all three for zero reads a live-looking width off a machine that is down. */
void engine_abi__machine__geometry(unsigned int* workers, unsigned int* chunks, unsigned int* chunk_nodes) {
    if (workers)      *workers      = engine__machine__zzpackage_state.workers;
    if (chunks)      *chunks      = engine__machine__zzpackage_state.chunks;
    if (chunk_nodes) *chunk_nodes = engine__machine__zzpackage_state.chunk_nodes;
}

}  /* extern "C" */

#endif /* SILVANN__ENGINE_ABI_MACHINE_CUH */
