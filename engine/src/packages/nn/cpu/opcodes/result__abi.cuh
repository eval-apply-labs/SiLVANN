#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_RESULT__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_RESULT__ABI_CUH
/* ══ THE VERBS THAT ANSWER A VALUE, AND THE ONE THAT READS IT ════════════════════════════════════════
 * ⚖ RULED, shape B: argmax, dot_product and at write their value into an `out` buffer and
 * answer that buffer, like every other verb — so a door that wants the value on the card takes the
 * buffer, and nothing waits. `nn__result__read` turns it into a value when the program needs one: in
 * mapped pinned RAM it watches the word land (~4.7 us, `MEASURED`), anywhere else it waits for the card
 * and copies it back. ▶ `contracts/objects/result.cuh` for the stamped word, and why it is stamped. */

#include <math.h>
#include "../doors.cuh"
#include "../../contracts/objects/result.cuh"

/* A fresh stamp: the kind, and a ticket no earlier call into any buffer shares (modulo 2^24, and only the
 * latest call into a buffer is ever compared). */
static inline uint64_t nn__result__zzprivate_stamp(uint64_t kind) {
    static uint64_t tickets = 0ull;
    const uint64_t t = __atomic_add_fetch(&tickets, 1ull, __ATOMIC_RELAXED) & NN__RESULT__TICKET_MASK;
    return (kind << NN__RESULT__KIND_SHIFT) | (t << NN__RESULT__TICKET_SHIFT);
}

/* The `out` operand of a value verb: somewhere a card can write, room for the word, and its stamp slot. */
static inline bool nn__result__zzprivate_out(const sys__heap_node* ref, uint64_t* at, uint64_t** slot) {
    uint64_t room = 0, host_at = 0;
    if (!nn__primitives__room(ref, at, &room)) return false;
    *slot = nn__primitives__result_slot(ref, &host_at);
    return *slot != 0 && room >= NN__RESULT__BYTES;
}

/* ── the index of the largest element ────────────────────────────────────────────────────────────────
 * ⭐⭐ IT ANSWERS AN INTEGER, WHICH IS WHY IT MATTERS MORE THAN ITS ARITHMETIC. Every other verb here
 * hands back a buffer; this hands back a NUMBER, and `engine_abi__answer__take` gives a program's integer answer
 * straight to the host. ⇒ a token id needs no buffer, no address and no DMA. */
static sys__heap_node nn__vector__zzprivate_argmax(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t x_at = 0, x_room = 0, o_at = 0, type = 0, n = 0; uint64_t* slot = 0;
    if (!nn__primitives__room(&argv[0], &x_at, &x_room) || !nn__primitives__shape(&argv[0], &type, &n))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (type != NN__DATATYPE_FP16) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    if (!nn__result__zzprivate_out(&argv[1], &o_at, &slot)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    if (n == 0ull) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);    /* no element to be the largest */
    if (n > 0xFFFFFFFFull) return sys__engine__abi__error(NN__RESULT__FAULT_TOO_LONG);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t stamp = nn__result__zzprivate_stamp(NN__RESULT__INT);
    *slot = stamp;
    nn->nn__result__argmax_fp16((uint64_t*)(uintptr_t)o_at, stamp, (const uint16_t*)(uintptr_t)x_at, n);
    return nn_abi__answer__operand(&argv[1]);
}

/* `(nn__result__argmax values out)` — the index of the largest element of an fp16 vector, as a 32-bit value in `out`, a
 * result buffer; `(nn__result__read out)` reads it. */
static sys__heap_node nn_abi__result__argmax(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_argmax(argv, argc, ctx);
}
/* `(nn__result__argmax_fp16 values out)` — the index of an fp16 vector's largest element, into a result buffer. */
static sys__heap_node nn_abi__result__argmax_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_argmax(argv, argc, ctx);
}

/* ══ ⭐⭐ THE DOT PRODUCT — one number, and the language can finally hold one ═══════════════════════
 * ⛔ A DIFFERENT OPERATION FROM THE POINTWISE PRODUCT, not another name for it: that one answers `n`
 * values, this one answers ONE. ▶ the header. */
static inline sys__heap_node nn__vector__zzprivate_dot_product(const sys__heap_node* argv, unsigned argc,
                                                                sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const unsigned index[2] = { 0u, 1u };
    uint64_t at[2] = { 0ull, 0ull }, length = 0ull, out_at = 0ull; uint64_t* slot = 0;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, index, 2u, NN__DATATYPE_FP16, at, &length);
    if (fault_reason == 0ull && length == 0ull) fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!nn__result__zzprivate_out(&argv[2], &out_at, &slot)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t stamp = nn__result__zzprivate_stamp(NN__RESULT__FLOAT);
    *slot = stamp;
    nn->nn__result__dot_product_fp16_fp16((uint64_t*)(uintptr_t)out_at, stamp, (const uint16_t*)(uintptr_t)at[0], (const uint16_t*)(uintptr_t)at[1],
                              length);
    return nn_abi__answer__operand(&argv[2]);
}
/* `(nn__result__dot_product first second out)` — `Σ first[i]·second[i]` over two fp16 vectors of one length, summed in
 * fp32, as a float in `out`, a result buffer (`nn__result__read` reads it). A length of zero is refused. */
static sys__heap_node nn_abi__result__dot_product(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_dot_product(argv, argc, ctx);
}
/* `(nn__result__dot_product_fp16_fp16 first second out)` — two fp16 vectors' dot product, into a result buffer. */
static sys__heap_node nn_abi__result__dot_product_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    return nn__vector__zzprivate_dot_product(argv, argc, ctx);
}

/* `(nn__result__element_at vector index out)` — element `index` of an fp16 vector, as a float in `out`, a result buffer.
 * A kernel and not a copy: it is ordered behind whatever wrote the vector, and landing in mapped RAM it is cheaper than a
 * copy of the same two bytes. An index past the vector's length is refused. */
static sys__heap_node nn_abi__result__element_at(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[1].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const unsigned index[1] = { 0u };
    uint64_t at[1] = { 0ull }, length = 0ull, out_at = 0ull; uint64_t* slot = 0;
    const uint64_t fault_reason = nn__vector__zzpackage_operands(argv, index, 1u, NN__DATATYPE_FP16, at, &length);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!nn__result__zzprivate_out(&argv[2], &out_at, &slot)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const uint64_t element = argv[1].args[0];
    if (element >= length) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t stamp = nn__result__zzprivate_stamp(NN__RESULT__FLOAT);
    *slot = stamp;
    nn->nn__result__element_at((uint64_t*)(uintptr_t)out_at, stamp, (const uint16_t*)(uintptr_t)at[0], element);
    return nn_abi__answer__operand(&argv[2]);
}

/* ── a draw from a distribution ───────────────────────────────────────────────────────────────────── */
/* `(nn__result__draw weights k top_p seed position out)` — one of `k` weights (halves, largest first, as
 * `nn__vector__top_k` leaves them) drawn after the top-p cut, as an integer in `out`: its place in `weights`, which `sys__node_array__get` turns into the
 * pick. The random number is `seed` and `position` hashed, so a seed replays its draws. */
static sys__heap_node nn_abi__result__draw(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t w_at = 0, w_room = 0, o_at = 0; uint64_t* slot = 0;
    if (argv[1].dtype != SYS__KIND__VALUE_INT || argv[2].dtype != SYS__KIND__VALUE_FLOAT || argv[3].dtype != SYS__KIND__VALUE_INT
     || argv[4].dtype != SYS__KIND__VALUE_INT || !nn__primitives__room(&argv[0], &w_at, &w_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!nn__result__zzprivate_out(&argv[5], &o_at, &slot)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const uint64_t k = argv[1].args[0];
    const float top_p = (float)sys__heap_node__real(argv[2].args[0]);
    if (k == 0ull || k > NN__VECTOR__TOP_K_MAX || !nn__primitives__fits(k, w_room) || !(top_p <= 1.0f))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t stamp = nn__result__zzprivate_stamp(NN__RESULT__INT);
    *slot = stamp;
    nn->nn__result__draw((uint64_t*)(uintptr_t)o_at, stamp, (const uint16_t*)(uintptr_t)w_at, k, top_p, argv[3].args[0],
                       argv[4].args[0]);
    return nn_abi__answer__operand(&argv[5]);
}

/* `(nn__result__read b)` — the value the last value verb wrote into b, as an INT or a FLOAT.
 * In mapped RAM the word is watched until it carries b's stamp; the watch is bounded, and past it the
 * card is waited for once, so a kernel that has not started yet is still answered and a buffer nothing was
 * ever written into is refused rather than waited on forever. Anywhere else the card is waited for and
 * the word copied back. */
static sys__heap_node nn_abi__result__read(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at = 0, room = 0, host_at = 0;
    if (!nn__primitives__room(&argv[0], &at, &room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t* slot = nn__primitives__result_slot(&argv[0], &host_at);
    if (slot == 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t stamp = *slot;
    if (stamp == 0ull || room < NN__RESULT__BYTES) return sys__engine__abi__error(NN__RESULT__FAULT_UNWRITTEN);
    if (nn__dispatcher__for(ctx) == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);

    uint64_t word = 0ull;
    if (host_at != 0ull) {
        const volatile uint64_t* w = (const volatile uint64_t*)(uintptr_t)host_at;
        for (uint32_t spin = 0u; spin < (1u << 16); ++spin) {
            word = *w;
            if ((word & NN__RESULT__STAMP_MASK) == stamp) break;
        }
        if ((word & NN__RESULT__STAMP_MASK) != stamp) {
            (void)sys__device__completed(ctx->family);
            word = *w;
        }
    } else if (!sys__device__completed(ctx->family)
            || !sys__memory__read(ctx->family, &word, (const void*)(uintptr_t)at, sizeof word)) {
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    }
    if ((word & NN__RESULT__STAMP_MASK) != stamp) return sys__engine__abi__error(NN__RESULT__FAULT_UNWRITTEN);

    const uint32_t bits = (uint32_t)(word & 0xFFFFFFFFull);
    sys__heap_node answer = sys__heap_node__nothing();
    answer.num_args = 0u; answer.op_code = 0ull;
    if ((stamp >> NN__RESULT__KIND_SHIFT) == NN__RESULT__INT) {
        answer.dtype = SYS__KIND__VALUE_INT;
        answer.args[0] = (uint64_t)bits;
    } else {
        union { uint32_t u; float f; } cast; cast.u = bits;
        answer.dtype = SYS__KIND__VALUE_FLOAT;
        answer.args[0] = sys__heap_node__real_bits((double)cast.f);
    }
    return answer;
}

SYS__ENGINE__ABI__ENTRY(nn_abi__result__argmax)
SYS__ENGINE__ABI__ENTRY(nn_abi__result__dot_product)
SYS__ENGINE__ABI__ENTRY(nn_abi__result__element_at)
SYS__ENGINE__ABI__ENTRY(nn_abi__result__argmax_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__result__dot_product_fp16_fp16)
SYS__ENGINE__ABI__ENTRY(nn_abi__result__read)
SYS__ENGINE__ABI__ENTRY(nn_abi__result__draw)

/* ⭐ A side channel on a device, made the first time and kept: a copy marked ready reads through it (▶ below). */
static sys_os__lock nn__buffer__zzprivate_side_lock = SYS_OS__LOCK_INIT;
typedef struct nn__buffer__side { bool used; sys__silicon_family__id family; uint64_t device; void* channel; } nn__buffer__side;
static nn__buffer__side nn__buffer__zzprivate_sides[SYS__SILICON__WORKERS_MAX];

/* Device `device` of `family`'s side channel, made the first time: 0 where none can be. Lock held. */
static void* nn__buffer__zzprivate_side_of(sys__silicon_family__id family, uint64_t device) {
    for (unsigned i = 0u; i < SYS__SILICON__WORKERS_MAX; ++i) {
        nn__buffer__side* c = &nn__buffer__zzprivate_sides[i];
        if (c->used && c->family == family && c->device == device) return c->channel;
        if (c->used) continue;
        if (!sys__side_channel__open(family, &c->channel)) return 0;
        c->used = true; c->family = family; c->device = device;
        return c->channel;
    }
    return 0;
}

/* ⭐ A WORKER'S BOUNCE, KEPT AND PINNED — the copy's bytes pass through it. ⚖ 2026-10-21 `MEASURED` on an MI50, a 5 KB copy
 *   while the card computes: 66 us through pageable memory, 16 through pinned; a 4 KB write after a 28 us kernel, 71
 *   against 50 — and the 35B's tier crosses twice a layer, the hand out and the CPU's sum back, both on the card's path.
 *   It is registered with both families of the crossing, so whichever is a card pins it (a CPU family's registration is
 *   nothing); made again when a copy is larger, or crosses between two others. ⛳ Its lock is held from the bounce's
 *   taking to the copy's end: a thread acting as a worker (▶ `sys__silicon__worker`) shares that worker's index, so the
 *   worker's own thread is not the only one. A static lock is zeroes, which both systems' initialisers are. */
typedef struct nn__buffer__bounce {
    unsigned char* at;
    uint64_t room;
    sys__silicon_family__id family[2];
    bool registered[2];
    sys_os__lock lock;
} nn__buffer__bounce;
static nn__buffer__bounce nn__buffer__zzprivate_bounces[SYS__SILICON__WORKERS_MAX];

static void nn__buffer__zzprivate_bounce_drop(nn__buffer__bounce* b) {
    for (unsigned i = 0u; i < 2u; ++i) if (b->registered[i]) sys__host_ram__unregister(b->family[i], b->at);
    sys_os__memory__aligned_free(b->at);        /* as it was allocated: Windows' _aligned_free */
    b->at = 0; b->room = 0ull; b->registered[0] = b->registered[1] = false;
}

/* Worker `w`'s bounce of at least `bytes` between `a` and `b`, registered with each, its lock taken — 0 where none can
 *   be made, the lock not held. A registration refused (the same family twice, say) leaves it pageable there, and still
 *   a bounce. */
static nn__buffer__bounce* nn__buffer__zzprivate_bounce(unsigned weight, uint64_t bytes, sys__silicon_family__id first, sys__silicon_family__id second) {
    if (weight >= SYS__SILICON__WORKERS_MAX) return 0;
    nn__buffer__bounce* c = &nn__buffer__zzprivate_bounces[weight];
    sys_os__lock__take(&c->lock);
    if (c->at != 0 && c->room >= bytes && c->family[0] == first && c->family[1] == second) return c;
    const uint64_t room = c->room > bytes ? c->room : (bytes + 4095ull) & ~4095ull;
    if (c->at != 0) nn__buffer__zzprivate_bounce_drop(c);
    c->at = (unsigned char*)sys_os__memory__aligned(4096u, (size_t)room);   /* the system's (Windows has no aligned_alloc) */
    if (c->at == 0) { sys_os__lock__give(&c->lock); return 0; }
    c->room = room; c->family[0] = first; c->family[1] = second;
    void* card_at = 0;
    c->registered[0] = sys__host_ram__register(first, c->at, (size_t)room, &card_at);
    c->registered[1] = second != first && sys__host_ram__register(second, c->at, (size_t)room, &card_at);
    return c;
}

/* ⭐⭐ `(nn__buffer__copy from to bytes [1])` -> `to`: `bytes` of `from`, wherever its bytes are, into `to`, one of this
 * verb's own worker. A buffer records the memory it was carved from — the pool of one worker, a card's or the CPU's
 * (`NN__BUFFER__OWNER`), fixed for its life whoever holds it — and its bytes are read through that worker's device, so
 * a program hands the copy the buffer an answer brought it and names no worker (⚖ 2026-11-11 *"no one names a worker
 * to read a computing variable, they just name the return variable"*): a worker's number in its place is refused NBNW,
 * a source that records no memory NBUN. ⚖ *"so in case of a single card or a single card type the buffer remains on gpu,
 * if there are different card types the program is written that it also copies the buffer out"* — so the program
 * says when a tensor crosses, and this is the crossing: the source's device bound and waited for (its work may
 * still be running), its bytes read into RAM, this worker's device bound again and the bytes written. On node03's
 * MI50s, which have no peer access, RAM is the only way between two cards anyway.
 * ⛔ THROUGH A BOUNCE OF ITS OWN, allocated for the copy and freed after it. A launch's blocks run on threads the
 *   engine starts for that launch and joins after it (`engine__launch__spread`), so a bounce kept by the thread would be
 *   lost with the thread, one a launch: `MEASURED` 2026-10-14 on node03 (measurements/2026-10-14_v080rc1_on_node03.md),
 *   the 35B with its experts on the CPU grew 37 KB a token and 12 KB a prompt's position, without end.
 * ⭐ WITH 1 AFTER THE BYTES, THE SOURCE IS READY — its writer waited for it (▶ ai_qwen_3's experts visit): it is read
 *   through a side channel of its device, beside whatever that device runs now, not after it. ⚖ 2026-10-20 *"i thought
 *   they were overlapping"*: waited for, the CPUs' copy of a card's hand waited for the card's own experts, queued just
 *   before, and the CPUs' experts ran after the card's instead of beside them. */
static sys__heap_node nn_abi__buffer__copy(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc >= 2u && argv[1].dtype == SYS__KIND__VALUE_INT) return sys__engine__abi__error(NN__BUFFER__FAULT_NAMED);
    if (argc != 3u && argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argc == 4u && (argv[3].dtype != SYS__KIND__VALUE_INT || argv[3].args[0] != 1u))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const bool ready = argc == 4u;
    uint64_t from = 0, from_room = 0, to = 0, to_room = 0;
    if (!nn__primitives__room_of_any(&argv[0], &from, &from_room)
     || !nn__primitives__room(&argv[1], &to, &to_room) || argv[2].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t bytes = argv[2].args[0];
    if (bytes == 0ull || bytes > from_room || bytes > to_room) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    /* ⛳ THE SOURCE IS READ WHEREVER ITS BYTES ARE — that is the crossing — through the device of the worker whose
     *   memory it was carved from, the one it records. */
    const uint64_t owner = nn__primitives__owner(&argv[0]);
    if (owner == 0ull) return sys__engine__abi__error(NN__BUFFER__FAULT_UNOWNED);
    const sys__engine__ctx* src = sys__engine__ctx_of((unsigned int)(owner - 1ull));
    if (src == 0 || src->fault_word == 0 || nn__dispatcher__for(ctx) == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const bool elsewhere = src->family != ctx->family || src->device != ctx->device;
    bool ok = !elsewhere || sys__device__bind(src->family, src->device);
    /* ⛳ made while the source is bound: a card family pins it on whichever card is bound, which any card reads */
    nn__buffer__bounce* kept = ok ? nn__buffer__zzprivate_bounce(sys__silicon__worker(), bytes, src->family, ctx->family) : 0;
    unsigned char* bounce = kept != 0 ? kept->at : (unsigned char*)malloc((size_t)bytes);
    if (bounce == 0) {
        if (elsewhere) (void)sys__device__bind(ctx->family, ctx->device);
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    }
    /* ⛳ a family with no side channel reads it as any other copy, waited for */
    void* side = 0;
    if (ready && ok) {
        sys_os__lock__take(&nn__buffer__zzprivate_side_lock);
        side = nn__buffer__zzprivate_side_of(src->family, (uint64_t)src->device);
        if (side != 0) ok = sys__side_channel__read(src->family, bounce, (const void*)(uintptr_t)from, (size_t)bytes, side);
        sys_os__lock__give(&nn__buffer__zzprivate_side_lock);
    }
    if (side == 0)
        ok = ok && sys__device__completed(src->family)
                && sys__memory__read(src->family, bounce, (const void*)(uintptr_t)from, (size_t)bytes);
    if (elsewhere) ok = sys__device__bind(ctx->family, ctx->device) && ok;
    ok = ok && sys__memory__write(ctx->family, (void*)(uintptr_t)to, bounce, (size_t)bytes);
    if (kept != 0) sys_os__lock__give(&kept->lock);
    else free(bounce);
    if (!ok) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    return nn_abi__answer__operand(&argv[1]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__buffer__copy)

/* `(nn__buffer__read_file destination handle:int offset:int) -> destination` — the file's bytes from `offset` into the
 * destination, as many as it holds: a buffer, a vector, a view of either, or a region — on a card straight from the file
 * where its family can (the family's `sys__file__read`), after the card's queue is done with what was there. Answers the
 * destination. A destination in a region is checked against it (MOOB) as every operand is; a span the file has not, or a
 * read the system refused (SFRD); a handle that names no file (OPCT). (v4 part 3, M1: the audit's V1 for a card.) */
static sys__heap_node nn_abi__buffer__read_file(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t to = 0ull, bytes = 0ull;
    if (!nn__primitives__room(&argv[0], &to, &bytes)) return sys__engine__abi__error(nn__primitives__room_refusal(&argv[0], SYS__OPCODES__FAULT_TYPE));
    if (argv[1].dtype != SYS__KIND__VALUE_INT || !sys_base__file__issued(argv[1].args[0])
        || argv[2].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const int64_t size = sys_os__file__size((sys_os__file)sys_base__file__descriptor(argv[1].args[0]));
    if (size < 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t offset = argv[2].args[0];
    if (offset > (uint64_t)size || bytes > (uint64_t)size - offset) return sys__engine__abi__error(SYS__FILE__FAULT_READ);
    if (ctx == 0 || ctx->family == SYS__SILICON_FAMILY__NONE || !sys__device__completed(ctx->family)
        || !sys__file__read(ctx->family, argv[1].args[0], offset, bytes, (void*)(uintptr_t)to))
        return sys__engine__abi__error(SYS__FILE__FAULT_READ);
    return nn_abi__answer__operand(&argv[0]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__buffer__read_file)

/* `(nn__vector__fill_random vector seed:int low:float high:float) -> vector` — every element of an fp16 or fp32 vector a
 * number drawn evenly from [low, high) by a generator seeded with `seed` (splitmix64): the same seed the same elements on
 * every machine and family — an autotune's probe data. Made on the host and written through the worker's family. Answers
 * the vector. A vector of another datatype refused (NPDT). (v4 part 3, M1: the audit's V16.) */
static sys__heap_node nn_abi__vector__fill_random(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at = 0ull, room = 0ull, datatype = 0ull, length = 0ull;
    if (!nn__primitives__room(&argv[0], &at, &room)) return sys__engine__abi__error(nn__primitives__room_refusal(&argv[0], SYS__OPCODES__FAULT_TYPE));
    if (!nn__primitives__shape(&argv[0], &datatype, &length) || argv[1].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    double bounds[2];
    for (unsigned i = 0u; i < 2u; ++i) {
        const sys__heap_node* b = &argv[2u + i];
        if (b->dtype == SYS__KIND__VALUE_FLOAT) bounds[i] = sys__heap_node__real(b->args[0]);
        else if (b->dtype == SYS__KIND__VALUE_INT) bounds[i] = (double)(int64_t)b->args[0];
        else return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    }
    if (datatype != NN__DATATYPE_FP16 && datatype != NN__DATATYPE_FP32) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    const uint64_t width = NN__DATATYPE_WIDTH(datatype);
    unsigned char* made = (unsigned char*)malloc((size_t)(length * width));
    if (made == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    uint64_t state = argv[1].args[0];
    for (uint64_t i = 0ull; i < length; ++i) {
        state += 0x9E3779B97F4A7C15ull;                                  /* splitmix64 */
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        const double unit = (double)(z >> 11) * (1.0 / 9007199254740992.0);   /* 53 bits: [0, 1) */
        const float value = (float)(bounds[0] + (bounds[1] - bounds[0]) * unit);
        if (datatype == NN__DATATYPE_FP32) memcpy(made + i * 4u, &value, 4u);
        else {
            bool over = false;
            const uint16_t half = nn__primitives__zzpackage_float_to_half(value, &over);
            memcpy(made + i * 2u, &half, 2u);
        }
    }
    const bool ok = ctx != 0 && ctx->family != SYS__SILICON_FAMILY__NONE && sys__device__completed(ctx->family)
                 && sys__memory__write(ctx->family, (void*)(uintptr_t)at, made, (size_t)(length * width));
    free(made);
    if (!ok) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    return nn_abi__answer__operand(&argv[0]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__fill_random)

/* One element of `datatype` — fp16 or fp32 — as its bytes at `to`. */
static inline void nn__result__zzprivate_element(unsigned char* to, uint64_t datatype, float value) {
    if (datatype == NN__DATATYPE_FP32) { memcpy(to, &value, 4u); return; }
    bool over = false;
    const uint16_t half = nn__primitives__zzpackage_float_to_half(value, &over);
    memcpy(to, &half, 2u);
}

/* `(nn__vector__fill vector value:float) -> vector` — every element of an fp16 or fp32 vector the value, rounded to it
 * once: a constant a model's program reads (a gain of one, an offset). Made on the host and written through the worker's
 * family. A vector of another datatype refused (NPDT). (v4 part 3, M1: the audit's V7.) */
static sys__heap_node nn_abi__vector__fill(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at = 0ull, room = 0ull, datatype = 0ull, length = 0ull;
    if (!nn__primitives__room(&argv[0], &at, &room)) return sys__engine__abi__error(nn__primitives__room_refusal(&argv[0], SYS__OPCODES__FAULT_TYPE));
    if (!nn__primitives__shape(&argv[0], &datatype, &length)
        || (argv[1].dtype != SYS__KIND__VALUE_FLOAT && argv[1].dtype != SYS__KIND__VALUE_INT))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (datatype != NN__DATATYPE_FP16 && datatype != NN__DATATYPE_FP32) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    const float value = argv[1].dtype == SYS__KIND__VALUE_FLOAT ? (float)sys__heap_node__real(argv[1].args[0])
                                                                 : (float)(int64_t)argv[1].args[0];
    const uint64_t width = NN__DATATYPE_WIDTH(datatype);
    unsigned char* made = (unsigned char*)malloc((size_t)(length * width));
    if (made == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    for (uint64_t i = 0ull; i < length; ++i) nn__result__zzprivate_element(made + i * width, datatype, value);
    const bool ok = ctx != 0 && ctx->family != SYS__SILICON_FAMILY__NONE && sys__device__completed(ctx->family)
                 && sys__memory__write(ctx->family, (void*)(uintptr_t)at, made, (size_t)(length * width));
    free(made);
    if (!ok) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    return nn_abi__answer__operand(&argv[0]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__fill)

/* `(nn__vector__signs_from_bits bits out [order:int]) -> out` — out's elements +1 or -1 from a plane of bits, a bit an
 * element, the first element the first byte's highest bit (numpy's `unpackbits`) — or its lowest, with `order` 1
 * (`bitorder="little"`, as a pack's `__signs__` plane is read): a set bit -1, a clear one +1 — a rotation's signs from a
 * pack's sign plane, exact in any datatype. `bits` holds at least a bit an element of out, an fp16 or fp32 vector (NPLN
 * where it is shorter, NPDT for another datatype); `bits` may be out's own first bytes. (v4 part 3, M1: the audit's V7.) */
static sys__heap_node nn_abi__vector__signs_from_bits(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u && argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argc == 3u && (argv[2].dtype != SYS__KIND__VALUE_INT || argv[2].args[0] > 1ull))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const bool lowest_first = argc == 3u && argv[2].args[0] == 1ull;
    uint64_t bits_at = 0ull, bits_room = 0ull, at = 0ull, room = 0ull, datatype = 0ull, length = 0ull;
    if (!nn__primitives__room(&argv[0], &bits_at, &bits_room)) return sys__engine__abi__error(nn__primitives__room_refusal(&argv[0], SYS__OPCODES__FAULT_TYPE));
    if (!nn__primitives__room(&argv[1], &at, &room)) return sys__engine__abi__error(nn__primitives__room_refusal(&argv[1], SYS__OPCODES__FAULT_TYPE));
    if (!nn__primitives__shape(&argv[1], &datatype, &length)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (datatype != NN__DATATYPE_FP16 && datatype != NN__DATATYPE_FP32) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    if (bits_room < (length + 7ull) / 8ull) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_LENGTH);
    const uint64_t width = NN__DATATYPE_WIDTH(datatype), plane = (length + 7ull) / 8ull;
    unsigned char* bits = (unsigned char*)malloc((size_t)plane);
    unsigned char* made = (unsigned char*)malloc((size_t)(length * width));
    bool ok = bits != 0 && made != 0 && ctx != 0 && ctx->family != SYS__SILICON_FAMILY__NONE
           && sys__device__completed(ctx->family)
           && sys__memory__read(ctx->family, bits, (const void*)(uintptr_t)bits_at, (size_t)plane);
    for (uint64_t i = 0ull; ok && i < length; ++i)
        nn__result__zzprivate_element(made + i * width, datatype,
                                      ((bits[i / 8ull] >> (lowest_first ? i % 8ull : 7u - i % 8ull)) & 1u) != 0u ? -1.0f : 1.0f);
    ok = ok && sys__memory__write(ctx->family, (void*)(uintptr_t)at, made, (size_t)(length * width));
    free(bits);
    free(made);
    if (!ok) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    return nn_abi__answer__operand(&argv[1]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__signs_from_bits)

/* `(nn__vector__angle_rows out frequencies:array first:int count:int scale:float position_scale:float) -> out` — the
 * rotary's table, rows `first .. first + count` of it: row `p` the cosines of `p · f` for each frequency `f` of the node
 * array, then their sines, each times `scale` and then times `position_scale`, worked out in double precision and
 * rounded once to fp32 — the bytes numpy makes of `(concatenate([cos(p·f), sin(p·f)]) · scale · position_scale)
 * .astype(float32)` (▶ mistral3.py's YaRN). Row `p` lies `p` rows from out's first byte; out an untyped buffer or an fp32
 * vector at least `first + count` rows long (NPBN where it is shorter, MOOB in a region). A frequency that is no number,
 * or a scale, refused (OPCT). (v4 part 3, M2: the audit's V8 — the table a program cannot make without a cosine.) */
static sys__heap_node nn_abi__vector__angle_rows(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t at = 0ull, room = 0ull, datatype = 0ull, length = 0ull;
    if (!nn__primitives__room(&argv[0], &at, &room)) return sys__engine__abi__error(nn__primitives__room_refusal(&argv[0], SYS__OPCODES__FAULT_TYPE));
    if (!nn__primitives__shape(&argv[0], &datatype, &length) || (datatype != NN__DATATYPE_NONE && datatype != NN__DATATYPE_FP32)
        || !sys__heap_node__carries_reference(argv[1].dtype) || argv[2].dtype != SYS__KIND__VALUE_INT
        || argv[3].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    double scales[2];
    for (unsigned i = 0u; i < 2u; ++i) {
        const sys__heap_node* s = &argv[4u + i];
        if (s->dtype == SYS__KIND__VALUE_FLOAT) scales[i] = sys__heap_node__real(s->args[0]);
        else if (s->dtype == SYS__KIND__VALUE_INT) scales[i] = (double)(int64_t)s->args[0];
        else return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    }
    const uint64_t frequencies = sys__node_array__length(argv[1].args[0]);
    const uint64_t first = argv[2].args[0], count = argv[3].args[0];
    if (frequencies == 0ull || frequencies > 4096ull || count == 0ull || first > (1ull << 32) || count > (1ull << 32))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t row_bytes = 2ull * frequencies * 4ull;
    if (first + count > room / row_bytes) return sys__engine__abi__error(nn__primitives__bounds_fault(&argv[0], NN__PRIMITIVES__FAULT_BOUNDS));
    double* f = (double*)malloc((size_t)(frequencies * sizeof(double)));
    float* made = (float*)malloc((size_t)(count * row_bytes));
    sys__node_array_walk w;
    bool ok = f != 0 && made != 0 && sys__node_array__walk(argv[1].args[0], 0ull, &w);
    for (uint64_t i = 0ull; ok && i < frequencies; ++i, sys__node_array__next(&w)) {
        const sys__heap_node* n = sys__node_array__walk_cell(&w);
        if (n != 0 && n->dtype == SYS__KIND__VALUE_FLOAT) f[i] = sys__heap_node__real(n->args[0]);
        else if (n != 0 && n->dtype == SYS__KIND__VALUE_INT) f[i] = (double)(int64_t)n->args[0];
        else ok = false;
    }
    for (uint64_t r = 0ull; ok && r < count; ++r) {
        const double position = (double)(first + r);
        float* row = made + r * 2ull * frequencies;
        for (uint64_t i = 0ull; i < frequencies; ++i) {
            const double angle = position * f[i];
            row[i]               = (float)((cos(angle) * scales[0]) * scales[1]);
            row[frequencies + i] = (float)((sin(angle) * scales[0]) * scales[1]);
        }
    }
    const bool fed = ok;
    ok = ok && ctx != 0 && ctx->family != SYS__SILICON_FAMILY__NONE && sys__device__completed(ctx->family)
         && sys__memory__write(ctx->family, (void*)(uintptr_t)(at + first * row_bytes), made, (size_t)(count * row_bytes));
    free(f);
    free(made);
    if (!fed) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (!ok) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    return nn_abi__answer__operand(&argv[0]);
}
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__angle_rows)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_RESULT__ABI_CUH */
