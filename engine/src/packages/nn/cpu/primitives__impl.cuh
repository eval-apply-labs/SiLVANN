#ifndef SILVANN__PACKAGES_NN_CPU_PRIMITIVES__IMPL_CUH
#define SILVANN__PACKAGES_NN_CPU_PRIMITIVES__IMPL_CUH
/* What this file needs, named where a reader — and an editor — can follow it. */

#include "primitives__header.cuh"        /* the contract these definitions answer */
#include "buffer__header.cuh"            /* what a buffer's node holds, and its kind */
#include "../../sys/cpu/list__header.cuh"       /* a form is a list, and the verb reads its arguments */
#include "../../sys/cpu/heap__header.cuh"       /* an offset to a place */
#include "../../sys/cpu/heap_object__header.cuh" /* asking what kind a reference names */
#include "../../sys/cpu/silicon/silicon__header.cuh"    /* the two arithmetic verbs the seam publishes */
#include "../../sys/cpu/opcodes/opcodes.cuh"            /* how a verb answers, and how it refuses */
#include "../../sys/cpu/node_array__header.cuh"         /* a plane table is a node array */
#include "../../sys/cpu/region.cuh"                     /* a region's span, and whether the worker reaches it */
#include "../contracts/objects/primitives.cuh" /* its constants and fault words */
#include "../contracts/objects/matrix.cuh"     /* a TurboQuant vector's words, the matrix's layout */
/* ══ nn — THE PRIMITIVES ═════════════════════════════════════════════════════════════════════════════
 * ▶ `primitives__header.cuh` for why these three, and why the resolver is shared.
 * ══════════════════════════════════════════════════════════════════════════════════════════════════ */


static __device__ inline bool nn__primitives__room(const sys__heap_node* ref,
                                                    uint64_t* at, uint64_t* bytes) {
    /* ⭐ ONLY THIS WORKER'S — ⚖ *"build owner check"*. A buffer of another worker names memory this worker's device
     *   may not reach at all: on node03 one MI50's kernel given another's address is a page fault that ends the
     *   process. Refused here, the one place every verb asks, with a word of its own. */
    const uint64_t owner = nn__primitives__owner(ref);
    if (owner != 0ull && owner != (uint64_t)sys__silicon__worker() + 1ull) {
        sys__fault__raise(0ull, NN__BUFFER__FAULT_OWNER);
        return false;
    }
    return nn__primitives__room_of_any(ref, at, bytes);
}

/* The owning worker plus one, of a buffer or a weights view — 0 for anything else, or one nobody tagged. */
static __device__ inline uint64_t nn__primitives__owner(const sys__heap_node* ref) {
    if (ref->dtype != SYS__KIND__OBJECT_REFERENCE) return 0ull;
    sys__heap_node* object = sys__heap__object_full_address(ref->args[0]);
    if (object == 0) return 0ull;
    if (sys__heap_object__is_type(object, NN__KIND__BUFFER))  return object->args[NN__BUFFER__OWNER];
    if (sys__heap_object__is_type(object, NN__KIND__WEIGHTS)) return object->args[NN__WEIGHTS__OWNER];
    if (sys__heap_object__is_type(object, NN__KIND__VECTOR)) {          /* a TurboQuant vector: its codes' worker */
        const sys__heap_node data = sys__heap_object__reference_to(object->args[NN__MATRIX__DATA]);
        return nn__primitives__owner(&data);
    }
    return 0ull;
}

/* Whether `bytes` from `at` may be read in `region` by the worker computing now: inside its span (else MOOB, raised), and a
 * worker that reaches it — a host region, a family of the processors'; a card's memory or a registered region, the family
 * and card it was made for (else NBOW, raised: another worker's memory). */
static __device__ inline bool nn__primitives__zzprivate_region_admits(uint64_t region, uint64_t at, uint64_t bytes) {
    if (!sys_base__region__holds(region, at, bytes)) {
        sys__fault__raise(0ull, SYS__MEMORY_BOUNDS__FAULT_OUT_OF_BOUNDS);
        return false;
    }
    const sys__engine__ctx* ctx = sys__engine__ctx_current();
    if (!sys_base__region__reachable(region, ctx == 0 ? SYS__SILICON_FAMILY__NONE : ctx->family, ctx == 0 ? 0u : ctx->device)) {
        sys__fault__raise(0ull, NN__BUFFER__FAULT_OWNER);
        return false;
    }
    return true;
}

static __device__ inline uint64_t nn__primitives__region_of(const sys__heap_node* ref) {
    if (!sys__heap_node__carries_reference(ref->dtype)) return 0ull;
    sys__heap_node* object = sys__heap__object_full_address(ref->args[0]);
    if (object == 0) return 0ull;
    if (sys__heap_object__is_type(object, SYS__KIND__MEMORY)) return ref->args[0];
    if (sys__heap_object__is_type(object, NN__KIND__WEIGHTS)) {
        const uint64_t held = object->args[NN__WEIGHTS__HELD];
        return held != 0ull && sys_base__region__is(held) ? held : 0ull;
    }
    if (sys__heap_object__is_type(object, NN__KIND__VECTOR)) {
        const sys__heap_node data = sys__heap_object__reference_to(object->args[NN__MATRIX__DATA]);
        return nn__primitives__region_of(&data);
    }
    return 0ull;
}

static __device__ inline uint64_t nn__primitives__bounds_fault(const sys__heap_node* ref, uint64_t fallback) {
    return nn__primitives__region_of(ref) != 0ull ? SYS__MEMORY_BOUNDS__FAULT_OUT_OF_BOUNDS : fallback;
}

static __device__ inline bool nn__primitives__room_of_any(const sys__heap_node* ref, uint64_t* at, uint64_t* bytes) {
    if (ref->dtype != SYS__KIND__OBJECT_REFERENCE) return false;
    sys__heap_node* object = sys__heap__object_full_address(ref->args[0]);
    if (object == 0) return false;
    /* ⭐⭐ TWO KINDS ANSWER "WHERE, AND HOW MUCH", AND THIS IS THE ONLY PLACE THAT ASKS. ⚖ RULED
     * — weights resident in a page reach the arithmetic through a kind of their own, and
     * teaching THIS FUNCTION about it is the whole of the change: EVERY compute verb in the package
     * asks its operands' address and length here and nowhere else, so a second arm here gives all of
     * them pages at once. ⛔ NO COUNT HERE — this file gains verbs, so a number would rot, and the one
     * that stood here said "nineteen" and was neither of the two figures a re-derivation produces.
     * ⛳ RE-DERIVE:  grep -c 'nn__primitives__room(' packages/nn/*.cuh
     * ⇒ ★ A CHOKEPOINT IS WORTH MORE THAN A CONVENTION — the thing that made this cheap is that nobody
     * ever read a buffer's address directly, which was a discipline until the moment it became leverage.
     * ⛳ AND THE ASYMMETRY IS DELIBERATE: a BUFFER taken by bytes derives its length from its class, because
     * the pool decided that; a vector's is the length it was asked for; a WEIGHTS reference carries its own,
     * because the slot it names holds several planes and its length is a fact about the plane rather than
     * about the room. */
    if (sys__heap_object__is_type(object, NN__KIND__BUFFER)) {
        const uint64_t shape = object->args[NN__BUFFER__SHAPE];
        *at    = object->args[NN__BUFFER__AT];
        *bytes = shape != 0ull ? NN__SHAPE__BYTES(shape) : nn__buffer__sizeof(object->args[NN__BUFFER__CLASS]);
    } else if (sys__heap_object__is_type(object, NN__KIND__WEIGHTS)) {
        *at    = object->args[NN__WEIGHTS__AT];
        *bytes = NN__SHAPE__BYTES(object->args[NN__WEIGHTS__SHAPE]);
        /* ⭐ A VIEW OVER A REGION HOLDS THE REGION ITSELF (▶ `zzpackage_view`), so its span is checked against the
         *   region it lies in before any launch: MOOB where it leaves it. A view of a pool's buffer holds the buffer, and
         *   passes as before with one more kind read. */
        const uint64_t held = object->args[NN__WEIGHTS__HELD];
        if (held != 0ull && sys_base__region__is(held) && !nn__primitives__zzprivate_region_admits(held, *at, *bytes))
            return false;
    } else if (sys__heap_object__is_type(object, SYS__KIND__MEMORY)) {
        /* ⭐ A REGION IS AN OPERAND OF UNTYPED BYTES, its whole span; a view types it (`nn__vector__view`). */
        sys_base__region__span(ref->args[0], at, bytes);
        if (!nn__primitives__zzprivate_region_admits(ref->args[0], *at, *bytes)) return false;
    } else if (sys__heap_object__is_type(object, NN__KIND__VECTOR)) {
        /* ⛳ A TURBOQUANT VECTOR ANSWERS FOR ITS CODES: where they are and how many bytes. Its scale is the matrix verbs'. */
        const sys__heap_node data = sys__heap_object__reference_to(object->args[NN__MATRIX__DATA]);
        return nn__primitives__room_of_any(&data, at, bytes);
    } else {
        return false;
    }
    return *at != 0ull && *bytes != 0ull;
}

static __device__ inline uint64_t nn__primitives__room_refusal(const sys__heap_node* ref, uint64_t fallback) {
    const uint64_t region = nn__primitives__region_of(ref);
    if (region == 0ull) return fallback;
    sys__heap_node* object = sys__heap__object_full_address(ref->args[0]);
    if (sys__heap_object__is_type(object, NN__KIND__VECTOR)) {          /* a TurboQuant vector: its codes, as `room` reads */
        const sys__heap_node data = sys__heap_object__reference_to(object->args[NN__MATRIX__DATA]);
        return nn__primitives__room_refusal(&data, fallback);
    }
    uint64_t at = 0ull, bytes = 0ull;
    if (sys__heap_object__is_type(object, SYS__KIND__MEMORY)) sys_base__region__span(ref->args[0], &at, &bytes);
    else if (sys__heap_object__is_type(object, NN__KIND__WEIGHTS)) {
        at = object->args[NN__WEIGHTS__AT];
        bytes = NN__SHAPE__BYTES(object->args[NN__WEIGHTS__SHAPE]);
    } else return fallback;
    if (!sys_base__region__holds(region, at, bytes)) return SYS__MEMORY_BOUNDS__FAULT_OUT_OF_BOUNDS;
    const sys__engine__ctx* ctx = sys__engine__ctx_current();
    if (!sys_base__region__reachable(region, ctx == 0 ? SYS__SILICON_FAMILY__NONE : ctx->family, ctx == 0 ? 0u : ctx->device))
        return NN__BUFFER__FAULT_OWNER;
    return fallback;
}

static __device__ inline bool nn__primitives__shape(const sys__heap_node* ref, uint64_t* datatype, uint64_t* length) {
    uint64_t at = 0ull, bytes = 0ull;
    if (!nn__primitives__room_of_any(ref, &at, &bytes)) return false;
    sys__heap_node* object = sys__heap__object_full_address(ref->args[0]);
    if (sys__heap_object__is_type(object, NN__KIND__VECTOR)) {          /* a TurboQuant vector: its width, its length */
        *datatype = object->args[NN__MATRIX__DATATYPE];
        *length   = object->args[NN__MATRIX__COLS];
        return true;
    }
    const uint64_t shape = sys__heap_object__is_type(object, NN__KIND__BUFFER) ? object->args[NN__BUFFER__SHAPE]
                                                                                 : object->args[NN__WEIGHTS__SHAPE];
    *datatype = NN__SHAPE__BUFFER_DATATYPE(shape) == NN__BUFFER__DATATYPE_VECTOR ? NN__SHAPE__VECTOR_DATATYPE(shape)
                                                                                : NN__DATATYPE_NONE;
    *length = bytes / NN__DATATYPE_WIDTH(*datatype);
    return true;
}

static __device__ inline uint64_t nn__primitives__same_length(const sys__heap_node* const* vectors, unsigned count,
                                                              uint64_t datatype, uint64_t* length) {
    for (unsigned i = 0u; i < count; ++i) {
        uint64_t d = 0ull, n = 0ull;
        if (!nn__primitives__shape(vectors[i], &d, &n) || d != datatype) return NN__PRIMITIVES__FAULT_DATATYPE;
        if (i == 0u) *length = n;
        else if (n != *length) return NN__PRIMITIVES__FAULT_LENGTH;
    }
    return 0ull;
}

/* The other two words a value verb and `nn__result__read` need, from the same two kinds `room()` knows:
 * where the program sees the bytes (0 when only the card can), and the word holding the stamp the next
 * value must carry. Answers 0 for anything that is neither kind. ▶ `contracts/objects/result.cuh`. */
static __device__ inline uint64_t* nn__primitives__result_slot(const sys__heap_node* ref, uint64_t* host_at) {
    *host_at = 0ull;
    if (ref->dtype != SYS__KIND__OBJECT_REFERENCE) return 0;
    sys__heap_node* object = sys__heap__object_full_address(ref->args[0]);
    if (object == 0) return 0;
    if (sys__heap_object__is_type(object, NN__KIND__BUFFER)) {
        *host_at = object->args[NN__BUFFER__HOST_AT];
        return &object->args[NN__BUFFER__STAMP];
    }
    if (sys__heap_object__is_type(object, NN__KIND__WEIGHTS)) {
        *host_at = object->args[NN__WEIGHTS__HOST_AT];
        return &object->args[NN__WEIGHTS__STAMP];
    }
    if (sys__heap_object__is_type(object, SYS__KIND__MEMORY)) {        /* a region: where the program sees it, if it does; no stamp */
        *host_at = sys_base__region__host_at(ref->args[0]);
        return 0;
    }
    return 0;
}

static __device__ inline bool nn__primitives__fits(uint64_t n, uint64_t room) {
    if (n != 0ull && n > 0xFFFFFFFFFFFFFFFFull / NN__PRIMITIVES__ELEMENT_BYTES) return false;
    return n * NN__PRIMITIVES__ELEMENT_BYTES <= room;
}

static bool nn__primitives__table(uint64_t table, unsigned planes, unsigned reals, unsigned length,
                                  uint64_t* at, uint64_t* room, uint64_t* v, float* r) {
    if (sys__node_array__length(table) < length) return false;
    sys__node_array_walk w;
    if (!sys__node_array__walk(table, 0ull, &w)) return false;
    for (unsigned i = 0u; i < length; ++i, sys__node_array__next(&w)) {
        const sys__heap_node* n = sys__node_array__walk_cell(&w);
        if (n == 0) return false;
        if (i < planes) { if (!nn__primitives__room(n, &at[i], &room[i])) return false; }
        else if (i < reals) { if (n->dtype != SYS__KIND__VALUE_INT) return false; v[i] = n->args[0]; }
        else if (n->dtype != SYS__KIND__VALUE_FLOAT) return false;
        else r[i] = (float)sys__heap_node__real(n->args[0]);
    }
    return true;
}

static bool nn__primitives__table_flag(uint64_t table, unsigned index) {
    if (sys__node_array__length(table) <= index) return false;
    const sys__heap_node n = sys__node_array__borrow(table, index);
    return n.dtype == SYS__KIND__VALUE_INT && n.args[0] == 1ull;
}
















/* ══ ⭐ THE GATE CHAIN — ▶ `primitives__header` for the transcription this came from ════════════════ */




/* ══ ⭐⭐ READING A BUFFER BY INDEX ═════════════════════════════════════════════════════════════════ */


/* ── `(nn__vector__elements_at x positions)` -> a list of floats ──────────────────────────────────
 * ⛔⛔ THE POSITIONS ARE WALKED TWICE — ONCE TO CHECK, ONCE TO GATHER — AND THAT IS DELIBERATE. Building
 * the answer as it went would leave a half-filled list to take apart on the first bad position, and a
 * refusal that has already allocated is a refusal with a leak behind it. ⇒ ★ VALIDATE THE WHOLE INPUT
 * BEFORE TAKING ANYTHING FROM THE HEAP, on any path that can still refuse. */
/* One element of `x` as the gather reads it: from the buffer's RAM view when it has one, and otherwise
 * through the worker's card.
 * ⛳ A CARD'S ADDRESS IS NEVER READ FROM THE CPU: it goes into a door or a card transfer, and the only
 * memory read here directly is a buffer's RAM view. Some hosts map a card's memory and a stray read
 * works there, slowly, so nothing at run time would say it happened. */
static inline uint16_t nn__vector__zzprivate_element(uint64_t x_at, uint64_t i, uint64_t host_at,
                                                     sys__silicon_family__id family) {
    if (host_at != 0ull) return ((const uint16_t*)(uintptr_t)host_at)[i];
    uint16_t h = 0x7E00u;                                    /* a NaN, if the card will not answer */
    (void)sys__memory__read(family, &h, (const void*)(uintptr_t)(x_at + i * sizeof h), sizeof h);
    return h;
}

static __device__ SYS__NOINLINE void nn_abi__vector__elements_at(sys__heap_node* base,
                                                                              uint64_t form) {
    (void)base;
    if (sys__sublist__length(form) != 3ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY); return; }
    const sys__heap_node xr = sys__sublist__nth(form, 1ull);
    const sys__heap_node pr = sys__sublist__nth(form, 2ull);

    /* ⭐⭐ BOTH LIST TAGS ARE ACCEPTED, AND THAT IS THE VERB'S CONTRACT RATHER THAN A LENIENCY. The
     * positions arrive one of exactly two ways and this verb is the meeting point of both:
     * ```
     *   QUOTED_LIST       a literal the program wrote   — `(nn__vector__elements_at v (3 0 7))`
     *   OBJECT_REFERENCE  a list something COMPUTED     — `(nn__vector__elements_at v (top_k ...))`
     * ```
     * ⛳ THE SECOND IS THE ONE THAT MATTERS: `top_k` answers a list of names, and refusing its tag here
     * would mean the two verbs ruled together on the same day could not be composed. ⛔ AND THE PAYLOAD
     * IS THE SAME OBJECT EITHER WAY — only the tag differs, so `sublist__is` is what actually decides
     * whether this is a list, and it is asked in both cases. ⇒ ★ A TAG SAYS HOW A VALUE GOT HERE; IT IS
     * NOT ALWAYS A CLAIM ABOUT WHAT THE VALUE IS. */
    uint64_t x_at = 0ull, x_room = 0ull;
    if ((pr.dtype != SYS__KIND__OBJECT_REFERENCE && pr.dtype != SYS__KIND__QUOTED_LIST)
        || !sys__sublist__is(pr.args[0])
        || !nn__primitives__room(&xr, &x_at, &x_room)) {
        sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE);
        return;
    }
    const uint64_t positions = pr.args[0];
    const uint64_t k = sys__sublist__length(positions);

    for (uint64_t j = 0ull; j < k; ++j) {
        const sys__heap_node p = sys__sublist__nth(positions, j);
        if (p.dtype != SYS__KIND__VALUE_INT) {
            sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE);
            return;
        }
        if (p.args[0] == 0xFFFFFFFFFFFFFFFFull || !nn__primitives__fits(p.args[0] + 1ull, x_room)) {
            sys__opcodes__fails(form, NN__PRIMITIVES__FAULT_BOUNDS);
            return;
        }
    }

    /* ⭐ ON THE CPU THE ELEMENTS ARE ON THE WORKER'S CARD, SO THEY ARE READ THROUGH IT — after waiting for
     * whatever wrote them — and never dereferenced from here. A buffer in RAM is read where it is. */
    const sys__engine__ctx* ctx = sys__engine__ctx_current();
    uint64_t host_at = 0ull;
    (void)nn__primitives__result_slot(&xr, &host_at);
    if (ctx == 0 || ctx->family == SYS__SILICON_FAMILY__NONE || !sys__device__completed(ctx->family)) {
        sys__opcodes__fails(form, NN__PRIMITIVES__FAULT_NO_DEVICE);
        return;
    }
    const uint64_t answer = sys__list__create();
    if (answer == 0ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }

    bool ok = true;
    for (uint64_t j = 0ull; ok && j < k; ++j) {
        const sys__heap_node p = sys__sublist__nth(positions, j);
        sys__heap_node cell = sys__heap_node__nothing();
        cell.dtype = SYS__KIND__VALUE_FLOAT; cell.num_args = 0u; cell.op_code = 0ull;
        cell.args[0] = sys__heap_node__real_bits(
                           (double)nn__primitives__zzpackage_half_to_float(nn__vector__zzprivate_element(x_at, p.args[0], host_at, ctx->family)));
        ok = sys__sublist__append(answer, &cell);
    }
    if (!ok) {
        (void)sys__heap_object__release(answer);
        sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE);
        return;
    }

    /* ⛔⛔⛔ THE ANSWER IS TAGGED `QUOTED_LIST`, AND AN `OBJECT_REFERENCE` HERE IS NOT A STYLE CHOICE —
     * IT IS A VERB THAT DESTROYS ITS OWN ANSWER. `becomes` collapses the form to its one value; the
     * evaluator then reaches `engine__eval__zzprivate_first_form`, whose test for *"something still to
     * evaluate"* is exactly **an `OBJECT_REFERENCE` that names a sublist**. A list answered under that
     * tag satisfies it, so the scan DESCENDS INTO THE ANSWER and applies its first element as a verb.
     * `MEASURED`: `(nn__vector__elements_at buf '(3 0))` answered `ENGINE__EVAL__FAULT_NOT_A_VERB`
     * — the evaluator trying to call `3`.
     * ⛳ `eval.cuh:82` STATES THE RULE FROM THE OTHER SIDE — *"a quoted list is `QUOTED_LIST`, so both
     * arms of an `if` sit untouched … which is why no verb needs marking to keep the scanner out of its
     * arguments"*. The same tag that keeps the scanner out of an ARGUMENT is what keeps it out of an
     * ANSWER, and nothing until now had answered with a list for that sentence to apply to.
     * ⇒ ★★ **A LIST IS THE ONE VALUE THAT IS ALSO A PROGRAM, SO RETURNING ONE IS A STATEMENT ABOUT
     * WHETHER IT SHOULD RUN.** Every other kind answers the same under either tag and the choice never
     * came up. ⛔ THIS BINDS `top_k` TOO, and for the same reason — ⚖ it was ruled on the same day to
     * answer *"the list of ints as nodes for the lisp"*, which walks into precisely this.
     * ⛳ AND THE HOLD IS UNCHANGED: `QUOTED_LIST` is one of the reference kinds
     * `sys__heap_node__carries_reference` names, so `becomes` takes its hold exactly as it would have. */
    sys__heap_node out = sys__heap_node__nothing();
    out.dtype = SYS__KIND__QUOTED_LIST; out.num_args = 0u; out.op_code = 0ull;
    out.args[0] = answer;
    sys__opcodes__becomes(form, &out);
    /* ⛳ `becomes` TOOK ITS OWN HOLD, so the creator's goes back here. ▶ the buffer-hold discipline: a
     * verb that hands an object to the form and keeps its hold has leaked one, and the pool recycles
     * instantly so the symptom lands somewhere else entirely. */
    (void)sys__heap_object__release(answer);
}
SYS__ENGINE__FORM__ENTRY(nn_abi__vector__elements_at)

/* ── ⭐⭐⭐ A VIEW — an `nn__weights` over the buffer's own bytes ───────────────────────────────────────────────
 * A view of a vector is a vector of its datatype: start and count in its elements, and the view records them. A view of
 * a buffer nobody typed counts in 2-byte units and is untyped as its source — or, given a datatype, counts in that
 * datatype's elements and is a vector of it: how a program types a plane it did not make (a slot's, the runtime's) for
 * the verbs that read their count from their vectors. A datatype given for a vector of another is refused (NPDT).
 * ⚖ 2026-12-06 *"i also still see the n in the vector functions"*: `range` named for what it answers. */
static __device__ SYS__NOINLINE void nn_abi__vector__view(sys__heap_node* base,
                                                                      uint64_t form) {
    (void)base;
    const uint64_t parts = sys__sublist__length(form);
    if (parts != 4ull && parts != 5ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY); return; }
    const sys__heap_node vr = sys__sublist__nth(form, 1ull);
    const sys__heap_node sc = sys__sublist__nth(form, 2ull);
    const sys__heap_node cc = sys__sublist__nth(form, 3ull);

    uint64_t v_at = 0ull, v_room = 0ull, v_type = 0ull, v_length = 0ull;
    if (sc.dtype != SYS__KIND__VALUE_INT || cc.dtype != SYS__KIND__VALUE_INT) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
    if (!nn__primitives__room(&vr, &v_at, &v_room)) {
        sys__opcodes__fails(form, nn__primitives__room_refusal(&vr, SYS__OPCODES__FAULT_TYPE));
        return;
    }
    if (!nn__primitives__shape(&vr, &v_type, &v_length)) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
    if (parts == 5ull) {
        const sys__heap_node dc = sys__sublist__nth(form, 4ull);
        if (dc.dtype != SYS__KIND__VALUE_INT) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
        const uint64_t typed = dc.args[0];
        if (!NN__DATATYPE_IS_ELEMENT(typed) || (v_type != NN__DATATYPE_NONE && v_type != typed)) {
            sys__opcodes__fails(form, NN__PRIMITIVES__FAULT_DATATYPE);
            return;
        }
        if (v_type == NN__DATATYPE_NONE) {                 /* the untyped source's 2-byte units, as the datatype's elements */
            v_length = v_length * 2ull / NN__DATATYPE_WIDTH(typed);
            v_type = typed;
        }
    }
    const uint64_t width = NN__DATATYPE_WIDTH(v_type);
    /* ⛳ A VIEW OF A VIEW IS ORDINARY AND COSTS NOTHING TO ALLOW: `room()` answers for an `nn__weights`
     * exactly as it does for a buffer, so the span below is checked against whatever this one names —
     * which for a view is already the narrowed span. Nesting therefore cannot widen. */
    const uint64_t start = sc.args[0], count = cc.args[0];

    /* ⛔⛔ THE SPAN IS CHECKED IN ELEMENTS AGAINST THE ROOM IN BYTES, AND BOTH COMPARISONS ARE AGAINST A
     * LENGTH RATHER THAN A COMPUTED ADDRESS — the same shape `plane` and the arena carve use, and for
     * the same reason: an address that has already wrapped compares as being inside. */
    if (count == 0ull || start > v_length || count > v_length - start) {
        sys__opcodes__fails(form, nn__primitives__bounds_fault(&vr, NN__PRIMITIVES__FAULT_BOUNDS));
        return;
    }
    const uint64_t at_byte = start * width;

    const uint64_t where = nn__primitives__zzpackage_view(&vr, v_at, at_byte,
                                                          v_type == NN__DATATYPE_NONE ? NN__SHAPE_OF_BYTES(count * width)
                                                              : NN__SHAPE_OF_VECTOR(v_type, count * width));
    if (where == 0ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
    const sys__heap_node ref = sys__heap_object__reference_to(where);
    sys__opcodes__becomes(form, &ref);
    (void)sys__heap_object__release(where);
}
SYS__ENGINE__FORM__ENTRY(nn_abi__vector__view)

/* A datatype's name as a value — 'fp16, 'tq4, 'tqfp16 … — spelled as a program spells it after `nn__vector__datatype__`
 * or `nn__matrix__datatype__`, and made as the composer makes that name where the verb runs (`sys__closure_bindings__quoted_name`):
 * the two compare equal. An error for a datatype with no name. The module's alone: a family's card side has no verb
 * context, so it is declared nowhere a family reads. */
static sys__heap_node nn__primitives__zzpackage_datatype_name(uint64_t datatype, sys__engine__ctx* ctx) {
    static const char* const spellings[NN__DATATYPES] = {
        "none", "fp16", "fp32", "byte", "tq1", "tq2", "tq3", "tq4", "tq5", "tq8", "int32", "tqfp16", "tqint8" };
    if (datatype == NN__DATATYPE_NONE || datatype >= NN__DATATYPES) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_DATATYPE);
    const char* spelled = spellings[datatype];
    uint64_t length = 0ull;
    while (spelled[length] != '\0') ++length;
    sys__heap_node name;
    if (!sys__closure_bindings__quoted_name(ctx == 0 ? 0 : ctx->base, (const uint8_t*)spelled, length, &name))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return name;
}

/* A view of the object `source` names, from `at_byte` past its address `source_at`, of shape `shape`. */
static __device__ inline uint64_t nn__primitives__zzpackage_view(const sys__heap_node* source, uint64_t source_at,
                                                                 uint64_t at_byte, uint64_t shape) {
    sys__heap_node* made = sys__heap__make(NN__KIND__WEIGHTS);
    if (made == 0) return 0ull;
    /* ⛔ THE BODY IS WRITTEN WHOLE, NOT ONLY THE TWO FIELDS THIS KIND USES — `sys__heap__make` writes the
     * head and leaves the body as whatever the chunk held, so setting two words would publish four of
     * somebody else's freed object. ▶ `nn__element_cache__view`, which says the same thing at more length. */
    made[1] = sys__heap_node__nothing();
    made[1].dtype = SYS__KIND__VALUE_INT; made[1].num_args = 0u; made[1].op_code = 0ull;
    made[1].args[NN__WEIGHTS__AT]    = source_at + at_byte;
    made[1].args[NN__WEIGHTS__SHAPE] = shape;
    made[1].args[NN__WEIGHTS__OWNER] = nn__primitives__owner(source);     /* a view is its source's worker's */
    /* ⭐⭐⭐ THE VIEW TAKES A HOLD ON WHAT IT LOOKS AT — ⚖ RULED: *"the base method should
     * hold and it is the developer responsibility to do a nohold only if it is sensible."* One hold,
     * taken once, given back by this kind's release hook when the last reference to the VIEW goes.
     * ⛳ A VIEW OF A VIEW HOLDS THE VIEW IT CAME FROM and not the buffer underneath; the release loop
     * drains the chain, so the buffer's hold goes when the last link does. ⚖ *"other references to the
     * view object are held by the view object itself."*
     * ⇒ ★★ THE DANGEROUS VERSION IS NOW THE ONE SOMEBODY WOULD HAVE TO ASK FOR, which is the whole of
     * the ruling: a borrowed span is a real optimisation and an unsafe default. */
    /* ⛳ A VIEW OVER A REGION HOLDS THE REGION ITSELF, a view of such a view too, so the check every operand passes
     *   (`room_of_any`) reads its region in one step. */
    const uint64_t region = nn__primitives__region_of(source);
    const uint64_t holds = region != 0ull ? region : source->args[0];
    (void)sys__heap_object__retain(holds);
    made[1].args[NN__WEIGHTS__HELD]  = holds;
    /* A cut of RAM the program can see is still RAM the program can see, at the same offset. */
    uint64_t host_at = 0ull;
    (void)nn__primitives__result_slot(source, &host_at);
    made[1].args[NN__WEIGHTS__HOST_AT] = host_at != 0ull ? host_at + at_byte : 0ull;
    made[1].args[NN__WEIGHTS__STAMP]   = 0ull;
    return sys__heap__offset(made + 1);
}

#endif /* SILVANN__PACKAGES_NN_CPU_PRIMITIVES__IMPL_CUH */
