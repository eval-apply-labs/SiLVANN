#ifndef SILVANN__ENGINE_ABI_SILICON_CUH
#define SILVANN__ENGINE_ABI_SILICON_CUH

/* ══ THE SILICON FAMILIES ═════════════════════════════════════════════════════════════════════════════
 * Which silicon family the package rooms and the worker are placed on, and how a wheel hands the
 * engine a family it loaded, asks which family a card goes to, and how many devices a family counts. */


extern "C" {

/* ⚖ *"we build for all architectures and depending on which one it is we choose"* — so the family the
 * worker and the package rooms are placed on is chosen here, by its spelling, before a boot; the machine
 * itself is always the host's. With no choice made a boot uses the first family offered, the host's.
 * Answers 1 when a family by that name was offered and 0 when not, and a refused name leaves the earlier
 * choice standing. ⛳ A machine that is already up keeps its worker and rooms where they are: the choice
 * is for the next boot, because moving live rooms to another family is not a thing a name can do. */
int engine_abi__silicon__choose(const char* name) {
    const sys__silicon_family__id family = sys__silicon_family__named(name);
    if (family == SYS__SILICON_FAMILY__NONE) return 0;
    engine__machine__zzpackage_silicon_family_wanted = family;
    return 1;
}

/* ⭐⭐ THE WORKERS THE NEXT BOOT STANDS UP — ⚖ *"go ahead with the multithreading"*: `n` devices, worker `w` the
 * family spelled `names[w]` and its device `devices[w]`, and worker `w` of the machine runs as it. Answers 1 when
 * every family was offered and every device is one it counts, 0 otherwise — and a refused list leaves the earlier
 * choice standing. `n` of 0 forgets the list: the next boot has one worker, as `choose_silicon` says. */
int engine_abi__worker__choose(unsigned int n, const char* const* names, const unsigned int* devices) {
    if (n > SYS__SILICON__WORKERS_MAX) return 0;
    sys__silicon_family__id family[SYS__SILICON__WORKERS_MAX];
    for (unsigned int w = 0u; w < n; ++w) {
        family[w] = sys__silicon_family__named(names[w]);
        if (family[w] == SYS__SILICON_FAMILY__NONE || devices[w] >= sys__device__count(family[w])) return 0;
    }
    for (unsigned int w = 0u; w < n; ++w) {
        engine__machine__zzpackage_wanted_family[w] = family[w];
        engine__machine__zzpackage_wanted_device[w] = devices[w];
    }
    engine__machine__zzpackage_wanted_count = n;
    return 1;
}

/* ⭐ THE CALLER'S THREAD ACTS AS WORKER `w` — its device bound for the bytes it moves, and every program it runs
 * through this door's machine run on worker `w` (▶ `engine/abi/running.cuh`) — until told
 * `-1`, back to worker 0. What a program run from out here uses to load a worker's weights into its own
 * arena and fill its own tables. 1 when it took, 0 for a worker the machine does not have. */
int engine_abi__worker__act_as(int w) {
    if (!engine__machine__zzpackage_live() || w >= (int)engine__machine__zzpackage_worker_count) return 0;
    const unsigned int as = w < 0 ? 0u : (unsigned int)w;
    if (!sys__device__bind(engine__machine__zzpackage_workers[as].family, engine__machine__zzpackage_workers[as].device)) return 0;
    sys__silicon__host_act_as(w < 0 ? -1 : w);
    return 1;
}

/* How many workers the machine that is up has, and which: worker `w`'s family spelling, and its device. */
unsigned int engine_abi__worker__count(void) { return engine__machine__zzpackage_up() ? engine__machine__zzpackage_worker_count : 0u; }
const char* engine_abi__worker__silicon(unsigned int w, unsigned int* device) {
    if (!engine__machine__zzpackage_up() || w >= engine__machine__zzpackage_worker_count) return 0;
    if (device) *device = engine__machine__zzpackage_workers[w].device;
    return sys__silicon_family__spelling(engine__machine__zzpackage_workers[w].family);
}

/* ⚖ *"the gpu side becomes a separate binary that is loaded at the start of the cpu session"* — and
 * *"the wheel carries the environment"*: the wheel loads the binary, resolves `silvann_silicon_family_get`,
 * and hands the table it answered here. 1 when its card is now in the table, 0 when it is refused — a
 * version this program does not read, a table too small, or a family that already has a card.
 * ⛳ THE PROGRAM NEVER LOADS A BINARY ITSELF, so it names no loader and no file suffix, and a platform's
 * way of finding a library is the platform's business. */
int engine_abi__silicon_family__offer(const void* family) {
    return sys__silicon_family__offer((const sys__silicon_family*)family) ? 1 : 0;
}

/* What a wheel needs to open a family without naming anything inside the program: the version this
 * program reads, the name of the entry every family exports, and — for a table it was answered — the
 * silicon that table's card is. Null for a table this program does not read. */
unsigned int engine_abi__silicon_family__version(void) { return SYS__SILICON_FAMILY__ABI_VERSION; }
const char* engine_abi__silicon_family__entry(void) { return SYS__SILICON_FAMILY__ENTRY; }
const char* engine_abi__silicon_family__silicon(const void* family) {
    const sys__silicon_family* p = (const sys__silicon_family*)family;
    if (p == 0 || p->abi_version != SYS__SILICON_FAMILY__ABI_VERSION) return 0;
    return p->name;
}

/* ⭐ WHICH SILICON FAMILY A CARD GOES TO, by the card's name — `gfx906`, `sm_86`: offered to every family
 * that includes it, highest number first, and given to the first whose binary opens and sees its cards.
 * `open` is the wheel's — it opens a family's binary and offers its table, answering whether it did — and
 * `devices` counts a family's cards once open. Answers the family's name, or null: a card no family
 * includes is unsupported, and one every family refused says why through the attempts below.
 * ⛳ ONE SESSION PER PROCESS, so a binary is opened once however many cards it takes, and a second family
 * of one vendor is never opened beside the first. ▶ `silicon_families/choose.cuh`. */
static silicon_families__session engine__machine__zzprivate_card_session;
static silicon_families__attempt engine__machine__zzprivate_card_attempts[SYS__SILICON_FAMILY__SLOTS];
static uint32_t                  engine__machine__zzprivate_card_attempt_count;

const char* engine_abi__silicon_family__choose(const char* card, silicon_families__open_fn open,
                                          silicon_families__count_fn devices, void* context) {
    if (card == 0 || open == 0 || devices == 0) return 0;
    const sys__silicon_family__id family = silicon_families__choose(
        silicon_families__rows, (uint32_t)SILICON_FAMILIES__COUNT, &engine__machine__zzprivate_card_session, card,
        open, devices, context, engine__machine__zzprivate_card_attempts, SYS__SILICON_FAMILY__SLOTS,
        &engine__machine__zzprivate_card_attempt_count);
    return silicon_families__name(family);
}

/* How many families the last card was offered to, and — for each, in order — its name and what came of
 * it, as a sentence. Null past the last. */
unsigned int engine_abi__silicon_family__attempts(void) { return engine__machine__zzprivate_card_attempt_count; }
const char* engine_abi__silicon_family__attempt(unsigned int i, const char** outcome) {
    if (i >= engine__machine__zzprivate_card_attempt_count) return 0;
    const silicon_families__attempt* a = &engine__machine__zzprivate_card_attempts[i];
    if (outcome != 0)
        *outcome = (a->outcome == SILICON_FAMILIES__TAKEN)          ? "taken"
                 : (a->outcome == SILICON_FAMILIES__WONT_OPEN)      ? "its binary would not open here"
                 : (a->outcome == SILICON_FAMILIES__SEES_NONE)      ? "it opened and sees no card of its own"
                 : "another family of its vendor is open in this process — this card needs a process of its own";
    return silicon_families__name(a->family);
}

/* How many devices a silicon has, counted by its family; 0 for one with no family loaded. */
unsigned int engine_abi__silicon__devices(const char* name) {
    const sys__silicon_family__id family = sys__silicon_family__named(name);
    return (family == SYS__SILICON_FAMILY__NONE) ? 0u : sys__device__count(family);
}

/* ⭐ WHAT DEVICE `index` OF A SILICON HAS FREE AND IN ALL (v4 part 3, R2): its family's `sys__memory__card_room`, asked on
 * the calling thread bound to that device for the call and put back after — what the start binds a card's budget from
 * (`sys__memory__card_<card>__bytes`). False for a silicon with no family loaded, or one with no card memory. */
bool engine_abi__silicon__card_room(const char* name, unsigned int index, unsigned long long* free_bytes,
                                    unsigned long long* total_bytes) {
    const sys__silicon_family__id family = sys__silicon_family__named(name);
    if (family == SYS__SILICON_FAMILY__NONE || index >= sys__device__count(family)) return false;
    const uint32_t was = sys__device__bound(family);
    if (was != index && !sys__device__bind(family, index)) return false;
    uint64_t free_now = 0ull, total = 0ull, piece_most = 0ull, alignment = 0ull;
    const bool room = sys__memory__card_room(family, &free_now, &total, &piece_most, &alignment);
    if (was != index && was != 0xFFFFFFFFu) (void)sys__device__bind(family, was);
    *free_bytes = (unsigned long long)free_now;
    *total_bytes = (unsigned long long)total;
    return room;
}

/* The spelling of the family the worker and the package rooms are on — or, with nothing up, the one a
 * boot would place them on. Null when no family was offered at all. */
const char* engine_abi__silicon__name(void) {
    const sys__silicon_family__id family = engine__machine__zzpackage_up() ? engine__machine__zzpackage_worker_silicon_family
        : (engine__machine__zzpackage_silicon_family_wanted != SYS__SILICON_FAMILY__NONE) ? engine__machine__zzpackage_silicon_family_wanted
        : sys__silicon_family__first();
    return sys__silicon_family__of(family) ? sys__silicon_family__spelling(family) : 0;
}

}  /* extern "C" */

#endif /* SILVANN__ENGINE_ABI_SILICON_CUH */
