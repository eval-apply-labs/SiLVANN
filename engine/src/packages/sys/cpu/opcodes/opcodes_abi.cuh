#ifndef SILVANN__PACKAGES_SYS_CPU_OPCODES_OPCODES_ABI_CUH
#define SILVANN__PACKAGES_SYS_CPU_OPCODES_OPCODES_ABI_CUH
/* ══ `sys` VERBS IN THE RULED SHAPE — the bodies. ▶ `verb_abi.cuh` for the bridge and who owns what. ══
 */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../../contracts/defaults.cuh"      /* the dials the verbs read */
#include "../heap_node__header.cuh"          /* the node every value in this language is made of */
#include "../heap__header.cuh"               /* where a verb's room comes from */
#include "../heap_object__header.cuh"        /* holds, types, clone and create */
#include "../closure_bindings__header.cuh"   /* names and their scopes */
#include "../computing_base__header.cuh"     /* compute, completed and result */
#include "../dictionary.cuh"                 /* put and get */
#include "../list__header.cuh"               /* the lists a verb is handed and answers */
#include "../../../manifest__header.cuh"     /* the packages this engine was built with, for package_has */
#include "../node_array__header.cuh"         /* the closure form a program travels as */
#include "../package__header.cuh"            /* package init */
#include "../procedure.cuh"                  /* defun */
#include "../string.cuh"                     /* a path's bytes, for file open */
#include "../../contracts/objects/file.cuh"  /* file open's fault word */
#include "../file_handles.cuh"               /* the handles a program holds, issued at the open */
#include "../file_roots.cuh"                 /* the folders a program may open a file under */
#include "../symbol.cuh"                     /* names by number */
#include "../system_register__header.cuh"    /* the register verbs */
#include "../silicon/silicon__header.cuh"    /* the worker a verb runs on */
#include "opcodes.cuh"                       /* truth, and the fault words every verb shares */
#include "verb_abi.cuh"                      /* the bridge these bodies are called through */
#include "opcodes_abi__header.cuh"           /* their declarations */

/* `(sys__eq a:any b:any) -> truth` — check if two values have the same kind and the same word: a number's value, an
 * object's reference — the same object, not two equal ones. */
static __device__ sys__heap_node sys_abi__eq(const sys__heap_node* argv, unsigned argc,
                                                        sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    return sys__opcodes__truth(argv[0].dtype == argv[1].dtype && argv[0].args[0] == argv[1].args[0]);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__eq)

/* ══ ⭐⭐ THE ARITHMETIC — TWO BODIES, TWELVE VERBS ═══════════════════════════════════════════════════
 *
 * Eight typed verbs choose their domain by name; four dispatchers choose it from the first operand's kind.
 * All twelve share the two bodies below, so the arithmetic has one definition.
 *
 * ⛳ `sys__opcodes__zzpackage_as_real` IS SHARED AS IT STANDS: it already takes a node rather than a
 * form.
 */

/* Two operands, for all twelve. Local to this section; undefined after the last of them. */
#define SYS__OPCODES__ZZABI_ARITY2 \
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);

/* The two bodies the twelve verbs share. ⛳ Each answers `false` for operands outside its domain and fills
 * `out` otherwise; the verb turns that into an error value or an answer. `which` picks the operation:
 * 0 adds, 1 subtracts, 2 compares, 3 multiplies. */
static __device__ inline bool sys_abi__int__pair(const sys__heap_node* argv, int which,
                                                            sys__heap_node* out) {
    const sys__heap_node a = argv[0];
    const sys__heap_node b = argv[1];
    /* ⛔ AN INT NARROWS NOTHING: its partner must be an int too. ⚖ *"an int adding a float won't."* */
    if (a.dtype != SYS__KIND__VALUE_INT || b.dtype != SYS__KIND__VALUE_INT) return false;
    /* ⚖ AN INT COMPARES SIGNED: `(sys__int__subtract 2 5)` wraps to the bits of -3, and a comparison that
     * read them unsigned would call it larger than every positive number. Add and subtract are the
     * same bits either way, so only the comparison has to say which it means. */
    if (which == 2) { *out = sys__opcodes__truth((int64_t)a.args[0] < (int64_t)b.args[0]); return true; }
    out->dtype = SYS__KIND__VALUE_INT; out->num_args = 0u; out->op_code = 0ull;
    out->args[0] = (which == 0) ? (a.args[0] + b.args[0]) : (which == 1) ? (a.args[0] - b.args[0]) : (a.args[0] * b.args[0]);
    return true;
}

static __device__ inline bool sys_abi__real__pair(const sys__heap_node* argv, int which,
                                                             sys__heap_node* out) {
    const sys__heap_node a = argv[0];
    const sys__heap_node b = argv[1];
    double av = 0.0, bv = 0.0;
    /* ⭐ THE FIRST OPERAND MUST BE A FLOAT — it is what chose this domain — while the SECOND may be
     * either, and an int widens into it. */
    if (a.dtype != SYS__KIND__VALUE_FLOAT || !sys__opcodes__zzpackage_as_real(&a, &av)
        || !sys__opcodes__zzpackage_as_real(&b, &bv)) return false;
    if (which == 2) { *out = sys__opcodes__truth(av < bv); return true; }
    out->dtype = SYS__KIND__VALUE_FLOAT; out->num_args = 0u; out->op_code = 0ull;
    out->args[0] = sys__heap_node__real_bits((which == 0) ? (av + bv) : (which == 1) ? (av - bv) : (av * bv));
    return true;
}

/* ── THE SIX TYPED VERBS ─────────────────────────────────────────────────────────────────────────────
 * ⛳ WRITTEN OUT RATHER THAN PASTED BY A MACRO, so each verb's name is in the text where a tool reading
 * the source can find it. The bodies are shared; only the six signatures repeat. */

/* `(sys__int__add a:int b:int) -> int` — integer addition: both arguments INT, anything else a TYPE error — nothing is
 * converted; the sum's low 64 bits. */
static __device__ sys__heap_node sys_abi__int__add(const sys__heap_node* argv, unsigned argc,
                                                              sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    if (!sys_abi__int__pair(argv, 0, &out)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* `(sys__float__add a:float b:number) -> float` — float addition: `a` a FLOAT, `b` a FLOAT or an INT widened into it —
 * an INT `a`, or anything else, a TYPE error. */
static __device__ sys__heap_node sys_abi__float__add(const sys__heap_node* argv, unsigned argc,
                                                                sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    if (!sys_abi__real__pair(argv, 0, &out)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* `(sys__int__subtract a:int b:int) -> int` — integer subtraction: both arguments INT, anything else a TYPE error — nothing
 * is converted; it wraps at 64 bits — `(sys__int__subtract 2 5)` is the bits of -3, which a comparison that read them
 * unsigned would call larger than every positive number; the int comparisons read them signed. */
static __device__ sys__heap_node sys_abi__int__subtract(const sys__heap_node* argv, unsigned argc,
                                                              sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    if (!sys_abi__int__pair(argv, 1, &out)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* `(sys__float__subtract a:float b:number) -> float` — float subtraction: `a` a FLOAT, `b` a FLOAT or an INT widened into it
 * — an INT `a`, or anything else, a TYPE error. */
static __device__ sys__heap_node sys_abi__float__subtract(const sys__heap_node* argv, unsigned argc,
                                                                sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    if (!sys_abi__real__pair(argv, 1, &out)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* `(sys__int__less_than a:int b:int) -> truth` — integer comparison: `#t` when `a < b`, compared signed; both arguments INT,
 * anything else a TYPE error — nothing is converted. */
static __device__ sys__heap_node sys_abi__int__less_than(const sys__heap_node* argv, unsigned argc,
                                                               sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    if (!sys_abi__int__pair(argv, 2, &out)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* `(sys__float__less_than a:float b:number) -> truth` — float comparison: `#t` when `a < b`; `a` a FLOAT, `b` a FLOAT or an
 * INT widened into it — an INT `a`, or anything else, a TYPE error. */
static __device__ sys__heap_node sys_abi__float__less_than(const sys__heap_node* argv, unsigned argc,
                                                                 sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    if (!sys_abi__real__pair(argv, 2, &out)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* An offset is a product — a row of a table is `row · width` in — and the two-arithmetic rule holds for it as for a sum:
 * the low 64 bits of an int's, wrapping as its sum does. */
/* `(sys__int__multiply a:int b:int) -> int` — integer multiplication: both arguments INT, anything else a TYPE error —
 * nothing is converted; the product's low 64 bits — a table's row `i` of `width` is `(sys__int__multiply i width)` in. */
static __device__ sys__heap_node sys_abi__int__multiply(const sys__heap_node* argv, unsigned argc,
                                                              sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    if (!sys_abi__int__pair(argv, 3, &out)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* `(sys__float__multiply a:float b:number) -> float` — float multiplication: `a` a FLOAT, `b` a FLOAT or an INT widened into
 * it — an INT `a`, or anything else, a TYPE error. */
static __device__ sys__heap_node sys_abi__float__multiply(const sys__heap_node* argv, unsigned argc,
                                                                sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    if (!sys_abi__real__pair(argv, 3, &out)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* ── THE FOUR DISPATCHERS ────────────────────────────────────────────────────────────────────────────
 * ⚖ *"add will take the first element, check its type and run the add for that type."* They choose a
 * domain and then answer; every int program ever frozen reduces exactly as it did before. */

/* `(sys__add a:number b:number) -> number` — `a + b` in `a`'s kind: an INT takes only an INT, a FLOAT a FLOAT or an INT
 * widened into it; anything else a TYPE error. */
static __device__ sys__heap_node sys_abi__add(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    bool mine = false;
    if (argv[0].dtype == SYS__KIND__VALUE_FLOAT)    mine = sys_abi__real__pair(argv, 0, &out);
    else if (argv[0].dtype == SYS__KIND__VALUE_INT) mine = sys_abi__int__pair(argv, 0, &out);
    if (!mine) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* `(sys__subtract a:number b:number) -> number` — `a - b` in `a`'s kind, as `sys__add`. */
static __device__ sys__heap_node sys_abi__subtract(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    bool mine = false;
    if (argv[0].dtype == SYS__KIND__VALUE_FLOAT)    mine = sys_abi__real__pair(argv, 1, &out);
    else if (argv[0].dtype == SYS__KIND__VALUE_INT) mine = sys_abi__int__pair(argv, 1, &out);
    if (!mine) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* `(sys__less_than a:number b:number) -> truth` — `#t` when `a < b`, in `a`'s kind as `sys__add`; an INT compares signed. */
static __device__ sys__heap_node sys_abi__less_than(const sys__heap_node* argv, unsigned argc,
                                                           sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    bool mine = false;
    if (argv[0].dtype == SYS__KIND__VALUE_FLOAT)    mine = sys_abi__real__pair(argv, 2, &out);
    else if (argv[0].dtype == SYS__KIND__VALUE_INT) mine = sys_abi__int__pair(argv, 2, &out);
    if (!mine) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* `(sys__multiply a:number b:number) -> number` — `a × b` in `a`'s kind, as `sys__add`. */
static __device__ sys__heap_node sys_abi__multiply(const sys__heap_node* argv, unsigned argc,
                                                          sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node out;
    bool mine = false;
    if (argv[0].dtype == SYS__KIND__VALUE_FLOAT)    mine = sys_abi__real__pair(argv, 3, &out);
    else if (argv[0].dtype == SYS__KIND__VALUE_INT) mine = sys_abi__int__pair(argv, 3, &out);
    if (!mine) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return out;
}

/* ── THE INTEGER DIVISION ────────────────────────────────────────────────────────
 * An int's own: a position's row of a ring is its remainder by the ring's rows, its group its quotient by the group's
 * size. Both read their operands signed and round toward zero, as C's `/` and `%` do and as Scheme's `quotient` and
 * `remainder`: `(quotient -7 2)` is -3 and `(remainder -7 2)` is -1, the dividend's sign, so `a = b · quotient +
 * remainder` always. The one quotient 64 bits do not hold, the least int by -1, wraps as a subtraction does: its
 * quotient the least int, its remainder 0. */
static __device__ inline uint64_t sys_abi__int__divide(const sys__heap_node* argv, sys__heap_node* quotient,
                                                       sys__heap_node* remainder) {
    if (argv[0].dtype != SYS__KIND__VALUE_INT || argv[1].dtype != SYS__KIND__VALUE_INT) return SYS__OPCODES__FAULT_TYPE;
    const int64_t a = (int64_t)argv[0].args[0], b = (int64_t)argv[1].args[0];
    if (b == 0) return SYS__OPCODES__FAULT_ZERO_DIVISOR;
    quotient->dtype = SYS__KIND__VALUE_INT; quotient->num_args = 0u; quotient->op_code = 0ull;
    remainder->dtype = SYS__KIND__VALUE_INT; remainder->num_args = 0u; remainder->op_code = 0ull;
    if (b == -1) { quotient->args[0] = 0ull - argv[0].args[0]; remainder->args[0] = 0ull; return 0ull; }
    quotient->args[0] = (uint64_t)(a / b);
    remainder->args[0] = (uint64_t)(a % b);
    return 0ull;
}

/* `(sys__int__quotient a:int b:int) -> int` — `a / b` rounded toward zero, both read signed: both arguments INT,
 * anything else a TYPE error; a `b` of 0 refused (OPCZ). */
static __device__ sys__heap_node sys_abi__int__quotient(const sys__heap_node* argv, unsigned argc,
                                                        sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node quotient, remainder;
    const uint64_t fault = sys_abi__int__divide(argv, &quotient, &remainder);
    if (fault != 0ull) return sys__engine__abi__error(fault);
    return quotient;
}

/* `(sys__int__remainder a:int b:int) -> int` — what `sys__int__quotient` leaves, `a - b · quotient`, its sign `a`'s:
 * both arguments INT, anything else a TYPE error; a `b` of 0 refused (OPCZ). */
static __device__ sys__heap_node sys_abi__int__remainder(const sys__heap_node* argv, unsigned argc,
                                                         sys__engine__ctx* ctx) {
    (void)ctx; SYS__OPCODES__ZZABI_ARITY2
    sys__heap_node quotient, remainder;
    const uint64_t fault = sys_abi__int__divide(argv, &quotient, &remainder);
    if (fault != 0ull) return sys__engine__abi__error(fault);
    return remainder;
}

#undef SYS__OPCODES__ZZABI_ARITY2

SYS__ENGINE__ABI__ENTRY(sys_abi__int__quotient)
SYS__ENGINE__ABI__ENTRY(sys_abi__int__remainder)

/* `(sys__float__of_number n) -> real` — the number as a real: an int converted (the nearest float64, as Python's
 * `float(n)`), a real itself. A config's `rope_theta` written either way read as one. Anything else refused (TYPE). */
static __device__ sys__heap_node sys_abi__float__of_number(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype == SYS__KIND__VALUE_FLOAT) return argv[0];
    if (argv[0].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const double value = (double)(int64_t)argv[0].args[0];
    sys__heap_node real = sys__heap_node__nothing();
    real.dtype = SYS__KIND__VALUE_FLOAT; real.num_args = 0u; real.op_code = 0ull;
    memcpy(&real.args[0], &value, sizeof value);
    return real;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__float__of_number)

/* `(sys__int__of_number n) -> int` — the number as an int: a real rounded toward zero (as Python's `int(x)`), an int
 * itself. A real past 64 bits signed, or not a number, refused (TYPE). */
static __device__ sys__heap_node sys_abi__int__of_number(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype == SYS__KIND__VALUE_INT) return argv[0];
    if (argv[0].dtype != SYS__KIND__VALUE_FLOAT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    double value;
    memcpy(&value, &argv[0].args[0], sizeof value);
    if (!(value > -9223372036854775808.0 && value < 9223372036854775808.0)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node whole = sys__heap_node__nothing();
    whole.dtype = SYS__KIND__VALUE_INT; whole.num_args = 0u; whole.op_code = 0ull;
    whole.args[0] = (uint64_t)(int64_t)value;
    return whole;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__int__of_number)
SYS__ENGINE__ABI__ENTRY(sys_abi__int__add)
SYS__ENGINE__ABI__ENTRY(sys_abi__float__add)
SYS__ENGINE__ABI__ENTRY(sys_abi__int__subtract)
SYS__ENGINE__ABI__ENTRY(sys_abi__float__subtract)
SYS__ENGINE__ABI__ENTRY(sys_abi__int__less_than)
SYS__ENGINE__ABI__ENTRY(sys_abi__float__less_than)
SYS__ENGINE__ABI__ENTRY(sys_abi__add)
SYS__ENGINE__ABI__ENTRY(sys_abi__subtract)
SYS__ENGINE__ABI__ENTRY(sys_abi__less_than)
SYS__ENGINE__ABI__ENTRY(sys_abi__int__multiply)
SYS__ENGINE__ABI__ENTRY(sys_abi__float__multiply)
SYS__ENGINE__ABI__ENTRY(sys_abi__multiply)

/* ══ ⭐⭐ THE OBJECT VERBS AND THE REGISTER'S TWO DOORS ═══════════════════════════════════════════════
 *
 * ⛔ EVERY VERB STATES ITS ARITY BEFORE IT READS AN OPERAND. `argv` holds exactly `argc` of them, and
 * `argv[0]` with `argc == 0` is uninitialised stack — not a refusal, an answer or a fault, just whatever
 * was there. A short call answers an ARITY error, and an error is a value the program can see.
 */

/* `(sys__list__clone x:list) -> list` — create a deep copy of the list `x` as a new heap object, in this worker's own memory,
 * answered as data; any other kind is refused.
 * ▶ `sys__engine__ctx.base`.
 * ⛳ THE COPY IS CARVED FROM THE ASKING WORKER'S OWN CHUNK, so one worker's liveness never depends on
 * another's. */
static __device__ sys__heap_node sys_abi__list__clone(const sys__heap_node* argv, unsigned argc,
                                                            sys__engine__ctx* ctx) {
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t copy = sys__heap_object__clone(argv[0].args[0], ctx->base);
    if (copy == 0ull) return sys__heap_node__nothing();   /* the clone already raised */
    /* ⚖⚖ A COPY IS A DATUM, NOT A FORM. As a plain object reference it would name a list, the scan in
     * `engine__eval__zzprivate_first_form` would descend into it, and the evaluator would try to apply its
     * first element as a verb. Something you have just been handed a copy of is data, and the tag says
     * so. `create` answers the same way for the same reason.
     * ⛳ The maker's hold on the copy is the hold this answers with; the bridge gives it back after
     * publishing. ▶ the ownership rule in `verb_abi.cuh`. */
    sys__heap_node made = sys__heap_object__reference_to(copy);
    if (sys__heap_node__carries_reference(made.dtype)) made.dtype = SYS__KIND__QUOTED_LIST;
    return made;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__list__clone)

/* `(sys__object__type x:any) -> int` — return the type of the object `x` refers to, as the number its kind's name is bound to;
 * a number or a truth is refused (TYPE).
 * The name to compare it against is already published: a kind's row in the shared node-type list carries the spelling
 * the host binds, so a composer
 * writes the kind and this answers with the same number. */
static __device__ sys__heap_node sys_abi__object__type(const sys__heap_node* argv, unsigned argc,
                                                           sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    /* ⛔ ONLY A REFERENCE HAS A KIND TO READ, AND ONLY AN ADDRESSABLE ONE. Finding an object's head is
     * arithmetic on the offset, so any number answers something — a plain `5` would be read as an offset
     * and answer the kind of whatever sits there. Anything else is refused as a TYPE error. */
    if (!sys__heap_node__carries_reference(argv[0].dtype)
        || !sys__heap_object__zzpackage_addressable(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node answer;
    answer.dtype    = SYS__KIND__VALUE_INT;
    answer.num_args = 0u;
    answer.op_code  = 0ull;
    answer.args[0]  = (uint64_t)sys__heap_object__type(
                          sys__heap_node__zzpackage_head(argv[0].args[0]) + 1);
    return answer;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__object__type)

/* `(sys__object__create kind:int arg:any …) -> any` — create a new object of the specified kind from up to five arguments of
 * the kind's own, answered as data.
 * The other verb here that needs an arena.
 * ⛳ THE ANSWER IS TAGGED A DATUM FOR EVERY KIND, NOT ONLY THE LISTS. Only a list is at risk from the scan,
 * but tagging just those would make what a constructor answers depend on WHICH constructor, and a caller
 * would have to know the difference to read the tag. */
static __device__ sys__heap_node sys_abi__object__create(const sys__heap_node* argv, unsigned argc,
                                                             sys__engine__ctx* ctx) {
    if (argc < 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    /* ⛳ THE LOOP READS ONLY THE OPERANDS THAT ARE THERE; a missing one is zero. Operands past the fifth
     * are not read.
     * ⛔ A SUCCESSFUL CALL THAT RAISES IS WORSE THAN A SILENT ONE: the fault channel is single-slot, so a
     * spurious word overwrites whatever a caller was about to be told, and the one instrument that says
     * something went wrong learns to cry wolf on the ordinary path. */
    sys__heap_node rest = sys__heap_node__nothing();
    for (uint32_t i = 0u; i < 5u; ++i)
        rest.args[i] = ((unsigned)i + 1u < argc) ? argv[(unsigned)i + 1u].args[0] : 0ull;
    rest.args[5] = 0ull;
    sys__heap_node made = sys__heap_object__create(ctx->base, (sys__kind)argv[0].args[0], &rest);
    /* ⚖⚖ A CONSTRUCTOR ANSWERS A DATUM, NOT A FORM: *"create tags its answer QUOTED_LIST"*. Without
     * the tag the scan descends into what was just built and runs it. */
    if (sys__heap_node__carries_reference(made.dtype)) made.dtype = SYS__KIND__QUOTED_LIST;
    return made;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__object__create)

/* `(sys__system_register__get element:int) -> any` — read an element of the system register: the value arrives with its
 * reference count already raised; nothing for an element that does not exist. */
static __device__ sys__heap_node sys_abi__system_register__get(const sys__heap_node* argv,
                                                                   unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    return sys__system_register__get((uint32_t)argv[0].args[0]);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__system_register__get)

/* `(sys__system_register__set element:int value:any) -> truth` — set an element of the system register to the value:
 * `#t` when it took the value, `#f` when it was refused, the fault channel saying why.
 * ⚖ 2026-12-04 *"system__register__set, yes return #t or #f"*: writing a NULL
 * into an element and being refused read differently. ⛳ No third cell saying what kind: ⚖ *"what kind" IS A
 * PROPERTY OF THE VALUE*, and a cell repeating it would be a second place for the answer to be wrong. */
static __device__ sys__heap_node sys_abi__system_register__set(const sys__heap_node* argv,
                                                                   unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    return sys__opcodes__truth(sys__system_register__set((uint32_t)argv[0].args[0], argv[1].dtype, argv[1].args[0]));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__system_register__set)

/* ══ ⭐⭐ A SCOPE PLACED BY HAND, AND THE BRANCH ══════════════════════════════════════════════════════
 *
 * ⛳ `if` ANSWERS A VALUE IT DID NOT MAKE — one of its own arms — so it takes a hold on it before
 * handing it over, and the bridge gives that hold back once the form has taken its own. `sys__closure_bindings__add`
 * answers a truth value, which holds nothing. `begin`, `prog1`, `sys__closure_bindings__remove` and `let` are the
 * evaluator's own control flow and keep the form-writing shape — the first three in `opcodes.cuh`,
 * `let` in `closure_bindings__impl.cuh`.
 */

/* `(sys__closure_bindings__add env:env 'name:name value:any …) -> truth` — create a new binding in an environment, a scope of
 * its own until `sys__closure_bindings__remove` leaves it.
 * ⛳ A scope lives in the LIST rather than
 * in the evaluator's control flow, which is what lets `let` leave a matching remove behind it. */
static __device__ sys__heap_node sys_abi__closure_bindings__add(const sys__heap_node* argv,
                                                                   unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    return sys__opcodes__truth(sys__closure_bindings__add(argv[0].args[0], &argv[1], &argv[2]));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__closure_bindings__add)

/* `(sys__if test:truth 'then:form 'else:form) -> any` — evaluate the test, then pick one arm or the other by its result
 * (`#t` or `#f`): the chosen arm is left where the form stood to run next, the other never evaluated; any other test is
 * refused.
 * It leaves the chosen arm, unquoted, where the whole form was, and the scan meets it next: a rewrite rather than a
 * call, so nothing
 * recurses and no frame is spent.
 * ⛳ THIS IS THE VERB THAT PROVES THE TIER HAS NO SPECIAL FORMS IN THE ABI'S SENSE. Unquoting is a KIND
 * and nothing else — `engine__eval__zzprivate_first_form` descends because the answer NAMES A LIST, not
 * because `if` asked it to. ⇒ ★★ CONTROL FLOW LIVES IN THE EVALUATOR'S SCAN, NOT IN THE VERBS.
 * ⛔ THE TEST MUST BE `#t` OR `#f`. There are three outcomes — true, false, or an error, which is a
 * value — so anything else is refused as a TYPE error rather than read as true. */
static __device__ sys__heap_node sys_abi__if(const sys__heap_node* argv, unsigned argc,
                                                         sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_TRUE && argv[0].dtype != SYS__KIND__VALUE_FALSE)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const sys__heap_node arm = argv[argv[0].dtype == SYS__KIND__VALUE_TRUE ? 1u : 2u];
    if (arm.dtype != SYS__KIND__QUOTED_LIST) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node chosen = arm;
    chosen.dtype = SYS__KIND__OBJECT_REFERENCE;
    (void)sys__heap_object__retain(chosen.args[0]);   /* ⛳ the hold the verb hands over */
    return chosen;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__if)

/* `(sys__unquote 'form:form) -> any` — a copy of the form, left where the call stood to run next — an `if` with one arm
 * and no test.
 * ⛳ `while` is NOT written with it: as a defun each turn nests inside the last, and ▶ `sys__while` holds one turn.
 * ⛔⛔ A COPY, BECAUSE RUNNING A FORM CONSUMES IT: the evaluator rewrites a form in place as it reduces it, so running the
 *   quoted form itself would leave `while`'s next turn a list already reduced — `MEASURED`, "EVAD" on the
 *   first turn. So the form is pictured and a running copy thawed from the picture, as `begin` gives a worker its program;
 *   the original is untouched and may be run again. A picture is thawed as it is.
 * ⛔ ONLY A QUOTED FORM — a value is already what it is, and running it has no meaning. */
static __device__ sys__heap_node sys_abi__unquote(const sys__heap_node* argv, unsigned argc,
                                                              sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t run = 0ull;
    if (argv[0].dtype == SYS__KIND__QUOTED_LIST) {
        const uint64_t picture = sys__sublist__deep_copy_to_node_array(argv[0].args[0]);
        if (picture == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);     /* the picturing raised */
        run = sys__list__thaw_running(picture);
        (void)sys__heap_object__release(picture);          /* ⛳ after the thaw, which reads it — as `begin` does */
    } else if (argv[0].dtype == SYS__KIND__QUOTED_ARRAY) {
        run = sys__list__thaw_running(argv[0].args[0]);
    } else {
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    }
    if (run == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node form = sys__heap_object__reference_to(run);   /* the copy's own hold, handed over */
    return form;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__unquote)

/* `(sys__funcall f:procedure arg:any …) -> any` — the procedure `f` — or the one a quoted name means where the call
 * runs — called with the arguments: the form becomes the call and runs where it stood.
 * The form becomes the call `(f arg …)`, run where it stands as `unquote` runs a form — an ordinary call, its
 * parameters bound as any call's. ⚖ 2026-12-04 *"yes add funcall"*: Common Lisp's `funcall`, the call of a procedure
 * chosen as a value — `(funcall (if c 'f 'g) x)`; `=>`'s `_` in a step's verb is written as one. Anything else as `f` is
 * refused (TYPE); a name that comes to no procedure is refused by the evaluator as any head that is not a verb. */
/* A quoted name's string, held where it had to be fetched (▶ below, beside `sys__package__has`). */
static __device__ inline uint64_t sys__opcodes__zzprivate_name_string(const sys__heap_node* cell, bool* held);
/* The verb a name spells, as the cell a form calls it by, into `head`: false where no package has a verb of the name. */
#define SYS__OPCODES__ZZPRIVATE_VERB_CELL(PKG, BASE, SPELLING, APPLY, NAME, ...)                                \
    if (!found && sys__string__holds(string, (const uint8_t*)(SPELLING), sizeof(SPELLING) - 1u)) {             \
        found = true; verb = (uint64_t)(NAME);                                                                    \
    }
#define SYS__OPCODES__ZZPRIVATE_VERB_CELL_GATHER(ID, NAME, ...) NAME##__LANGUAGE_CONTRACT__VERBS(SYS__OPCODES__ZZPRIVATE_VERB_CELL, NAME)
static __device__ inline bool sys__opcodes__zzprivate_verb_cell(const sys__heap_node* name, sys__heap_node* head) {
    bool held = false, found = false;
    uint64_t verb = 0ull;
    const uint64_t string = sys__opcodes__zzprivate_name_string(name, &held);
    if (string == 0ull) return false;
    PACKAGE_LIST(SYS__OPCODES__ZZPRIVATE_VERB_CELL_GATHER)
    if (held) (void)sys__heap_object__release(string);
    if (!found) return false;
    *head = sys__heap_node__nothing();
    head->dtype = SYS__KIND__STANDARD; head->num_args = 0u; head->op_code = verb; head->args[0] = 0ull;
    return true;
}
#undef SYS__OPCODES__ZZPRIVATE_VERB_CELL_GATHER
#undef SYS__OPCODES__ZZPRIVATE_VERB_CELL

static __device__ sys__heap_node sys_abi__funcall(const sys__heap_node* argv, unsigned argc,
                                                              sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc < 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    sys__heap_node head = argv[0];
    /* ⭐ A NAME THAT SPELLS A VERB CALLS THE VERB — ⚖ 2026-12-05 *"go ahead with the rest of the language needs"*: a generic
     * builds the name of the conversion it wants (`sys__string__concatenate`, `sys__string__to_name`) and calls it. A verb's name wins over a
     * binding of the same spelling, as it does where a program writes it at the head of a form. A string becomes its name
     * with `sys__string__to_name`. */
    const bool named = head.dtype == SYS__KIND__QUOTED_NAME || head.dtype == SYS__KIND__QUOTED_STRING_NAME;
    if (named && sys__opcodes__zzprivate_verb_cell(&argv[0], &head)) { /* the verb's cell */ }
    else if (head.dtype == SYS__KIND__QUOTED_NAME)        head.dtype = SYS__KIND__BINDING_REFERENCE;
    else if (head.dtype == SYS__KIND__QUOTED_STRING_NAME) head.dtype = SYS__KIND__STRING_BINDING_REFERENCE;
    else if (head.dtype != SYS__KIND__PROCEDURE_REFERENCE) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t call = sys__list__create();
    if (call == 0ull) return sys__heap_node__nothing();          /* the making already raised */
    bool ok = sys__sublist__append(call, &head);
    for (unsigned i = 1u; ok && i < argc; ++i) ok = sys__sublist__append(call, &argv[i]);
    if (!ok) {
        (void)sys__heap_object__release(call);
        return sys__heap_node__nothing();                        /* the append already raised */
    }
    return sys__heap_object__reference_to(call);                 /* the list's own hold, handed over */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__funcall)

/* ══ ⭐⭐ THE REST — the environment's pair, the dispatch trio, the dictionary, a package's init, `defun` ══
 *
 * ⛳ EACH IS AN ARITY GUARD AND A TYPE CHECK IN FRONT OF THE CALL IT NAMES. `package_init` and `defun`
 * have more to say, and say it at their own site. */

/* `(sys__closure_bindings__viewonly env:env) -> array` — generate a QUOTED_ARRAY of what the scopes mean, for a worker to be
 * handed: its reads fall through to it, its writes stay its own.
 * ⭐⭐ IT IS PUBLISHED BECAUSE DISPATCHING NEEDS IT AND NOTHING ELSE CAN MAKE ONE. A computation sent to
 * another worker is sent a SNAPSHOT: the receiving worker builds its own scopes over it, so a read falls
 * through to the snapshot and a write never leaves the scopes. Handing over the environment itself would
 * have two workers writing one scope stack.
 * ⛳ AND IT IS A PICTURE RATHER THAN A WINDOW, which is what makes it safe to hand to sixty readers:
 * nothing the source binds afterwards appears in it. */
static __device__ sys__heap_node sys_abi__closure_bindings__viewonly(const sys__heap_node* argv, unsigned argc,
                                                               sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__closure_bindings__is(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t array = sys__closure_bindings__create_viewonly_array(argv[0].args[0]);
    /* ⛔ THE WORD SAYS THE MAKING FAILED AND NOT WHY: an environment with no symbols, a carve with no
     * room and a refused placement all answer zero, and each raised its own word where it happened — so
     * the log has the cause and the program is handed only what this site can know. */
    if (array == 0ull) return sys__engine__abi__error(SYS__CLOSURE_BINDINGS__FAULT_NO_VIEW);
    sys__heap_node said;
    said.dtype = SYS__KIND__QUOTED_ARRAY; said.num_args = 0u; said.op_code = 0ull; said.args[0] = array;
    return said;                      /* ⛳ the maker's hold IS what the verb hands over */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__closure_bindings__viewonly)

/* `(sys__closure_bindings__set env:env 'name:name value:any) -> truth` — change what a name already means in the specified
 * environment — what `set!` lowers to; a name nobody bound is refused.
 * The name arrives quoted, so the scanner leaves it alone and this is handed the symbol rather than what it currently
 * means.
 * ⛳ IT ANSWERS `#t` OR THE ERROR ITSELF, AND THERE IS NO NO: every way this can fail is a refusal rather
 * than a negative result. ⛔ The error carries `SYS__CLOSURE_BINDINGS__FAULT_NO_SCOPE` whichever refusal it met —
 * a value that is nothing, a reference that is not a bindings, a name with no scope of its own. Which of
 * them it was goes to the fault channel, raised by the set before it answers. */
static __device__ sys__heap_node sys_abi__closure_bindings__set(const sys__heap_node* argv,
                                                                   unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    /* ⛳ 0 FOR THE ENVIRONMENT IS THE ONE THIS COMPUTATION RUNS IN — ▶ `sys__closure_bindings__zzpackage_named` */
    if (sys__closure_bindings__set(sys__closure_bindings__zzpackage_named(ctx->base, argv[0].args[0]), &argv[1], &argv[2]))
        return sys__opcodes__truth(true);
    return sys__engine__abi__error(SYS__CLOSURE_BINDINGS__FAULT_NO_SCOPE);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__closure_bindings__set)

/* `(sys__closure_bindings__define env:env 'name:name value:any) -> truth` — the name set where this environment holds it,
 * entered here where it does not — what `define` lowers to.
 * It answers `#t`, or `#f` where the cell is no name or the environment no bindings — raised by the lookup — as
 * `sys__closure_bindings__add` answers. */
static __device__ sys__heap_node sys_abi__closure_bindings__define(const sys__heap_node* argv,
                                                                      unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    /* ⛳ 0 FOR THE ENVIRONMENT IS THE ONE THIS COMPUTATION RUNS IN — ▶ `sys__closure_bindings__zzpackage_named` */
    return sys__opcodes__truth(sys__closure_bindings__define(sys__closure_bindings__zzpackage_named(ctx->base, argv[0].args[0]),
                                                     &argv[1], &argv[2]));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__closure_bindings__define)

/* ── THE DISPATCH TRIO. A request addresses a worker by its number, and its value goes into an answer. ─────── */

/* `(sys__scheduler__add worker:int names:array actions:form [answer:answer]) -> answer` — queue a computation on
 * another worker while this one carries on, its value going into the answer — `answer`, or a new one when it is left
 * out — read with `sys__answer__ready` and `sys__answer__wait`. The computation is the closure form `actions` run in
 * the closure starter bindings `names`, the closure made where it runs: the form carries no environment, so one form
 * runs in any bindings it is handed with.
 * ⚖ 2026-11-05 *"(sys__scheduler__add CU names expert result) repeated with as much as
 * the async results are needed"* · *"sys__scheduler__add returns an object, which we can bind with let"*.
 * ⭐⭐ IT QUEUES A REQUEST (▶ `scheduler__header.cuh`): the worker runs its queue in the order it arrived whenever its
 * base is free, so work handed to a worker that is computing waits its turn, and any number of workers can hand one
 * work at once.
 * ⭐ THE ANSWER IS THE ONLY WAY TO WHAT IT CAME TO: nothing is recorded against the worker, so a program keeps the answer
 * it is handed — bound, or in an array — and reads it there.
 * ⭐ BOTH OPERANDS ARE READ-ONLY COPIES, AND THAT IS WHY THIS IS SAFE AT SIXTY WORKERS: the receiving worker
 * thaws its own program out of one and builds its own scopes over the other, so nothing either worker
 * writes is anything the other can see. ⛔ An environment is refused here although the machinery beneath
 * would accept one — a program dispatching elsewhere would be handing a second worker one scope stack. The answer is
 * the one thing both see, and it is written once, by the worker that finishes, under its own lock.
 * ⛳ The actions arrive unevaluated with no marking, because a closure form is a `QUOTED_ARRAY` and the scan
 * descends only into a reference naming a list.
 * ⛳ THE SHAPES ARE CHECKED BEFORE ANYTHING IS QUEUED, so a refused compute leaves every queue as it found it.
 * What is checked is what the offset NAMES, never how the cell is tagged: a closure form carried inside a closure
 * form comes back from the thaw as an `OBJECT_REFERENCE`, same offset, same array.
 * ⛔ A WORKER IS NOT HANDED ITS OWN WORK: it takes from its queue only when it parks, and it is running this
 * program, so the value would never come — refused BUSY (▶ `sys__scheduler__continue` for a step that goes on there).
 * ⛔ EVERY NO IS AN ERROR SAYING WHICH — the worker it runs on, one never started, an operand of the wrong shape, an
 * answer a computation is still on its way to and a queue with no room are five different repairs. */
static __device__ sys__heap_node sys_abi__scheduler__add(const sys__heap_node* argv, unsigned argc,
                                                              sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 3u && argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT
     || !sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !sys__heap_node__carries_reference(argv[2].dtype) || !sys__node_array__is(argv[2].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argc == 4u && (!sys__heap_node__carries_reference(argv[3].dtype) || !sys__answer__is(argv[3].args[0])))
        return sys__engine__abi__error(SYS__ANSWER__FAULT_KIND);
    if (argv[0].args[0] >= (uint64_t)sys__silicon__launch_width())
        return sys__engine__abi__error(SYS__COMPUTING_BASE__FAULT_NO_WORKER);
    const sys__heap_node* there = sys__computing_base__get((uint32_t)argv[0].args[0]);
    if (there == 0 || !sys__computing_base__is(there))
        return sys__engine__abi__error(SYS__COMPUTING_BASE__FAULT_NO_WORKER);
    const uint32_t me = (uint32_t)sys__silicon__worker_id(), cu = (uint32_t)argv[0].args[0];
    if (cu == me) return sys__engine__abi__error(SYS__COMPUTING_BASE__FAULT_BUSY);
    /* ⛳ A NEW ANSWER IS THE MAKER'S HOLD HANDED OVER; A GIVEN ONE IS HELD ONCE MORE for the hand-back. */
    const uint64_t answer = argc == 4u ? argv[3].args[0] : sys__answer__create();
    if (answer == 0ull) return sys__engine__abi__error(SYS__SCHEDULER__FAULT_NOT_QUEUED);
    if (argc == 4u) (void)sys__heap_object__retain(answer);
    if (!sys__scheduler__add(cu, argv[1].args[0], argv[2].args[0], answer)) {
        const uint64_t fault_reason = sys__scheduler__zzpackage_killed(sys__scheduler__pid()) ? SYS__SCHEDULER__FAULT_KILLED
                                    : sys__answer__state(answer) == SYS__ANSWER__WAITING ? SYS__ANSWER__FAULT_BUSY
                                                                                         : SYS__SCHEDULER__FAULT_NOT_QUEUED;
        (void)sys__heap_object__release(answer);
        return sys__engine__abi__error(fault_reason);
    }
    return sys__heap_object__reference_to(answer);                /* ⛳ a hold handed over; the bridge gives it back */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__scheduler__add)

/* ⭐ THE DATA'S END AND THE WORKER'S ARE TWO VERBS (⚖ 2026-11-11 *"we need a sys__wait_for_result function so it is
 * separated the data from the compute end"*): `sys__answer__ready` and `sys__answer__wait` read an answer, and only an answer
 * — what a computation came to reaches a program through the answer it was asked into, never through the worker that
 * ran it; `sys__worker__wait_idle` asks a worker whether it is idle, and hands nothing over. The preamble of the two that read an
 * answer: the answer an operand is, borrowed, or 0 with the reason in `fault_reason`. */
static __device__ inline uint64_t sys_abi__answer__of(const sys__heap_node* argv, unsigned argc,
                                                                 uint64_t* fault_reason) {
    if (argc != 1u) { *fault_reason = SYS__OPCODES__FAULT_ARITY; return 0ull; }
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__answer__is(argv[0].args[0])) {
        *fault_reason = SYS__ANSWER__FAULT_KIND;         /* a worker, or anything else: the data is read from its answer */
        return 0ull;
    }
    const uint64_t answer = argv[0].args[0];
    /* ⛔ ONE NOBODY ASKED FOR WILL NEVER BE READY, so it is refused rather than polled or waited on for good. */
    if (sys__answer__state(answer) == SYS__ANSWER__EMPTY) {
        *fault_reason = SYS__SCHEDULER__FAULT_NOT_ASKED;
        return 0ull;
    }
    *fault_reason = 0ull;
    return answer;
}

/* `(sys__answer__ready answer:answer) -> truth` — `#t` once the value is there, `#f` while it is on its way: whether the
 * computing is still waiting or the result is ready, not whether it went well.
 * ⚖ *"sys__result r only tells us if the computing is still
 * waiting or if the result is ready"*.
 * ⛳ IT SAYS WHETHER THE VALUE IS THERE, NOT WHETHER IT WENT WELL — an error is a value too, and what
 * happened is `sys__answer__wait`'s to hand over. It reads one word and takes no lock, so a program may ask as often
 * as it likes. */
static __device__ sys__heap_node sys_abi__answer__ready(const sys__heap_node* argv, unsigned argc,
                                                             sys__engine__ctx* ctx) {
    (void)ctx;
    uint64_t fault_reason = 0ull;
    const uint64_t answer = sys_abi__answer__of(argv, argc, &fault_reason);
    if (answer == 0ull) return sys__engine__abi__error(fault_reason);
    return sys__opcodes__truth(sys__answer__state(answer) == SYS__ANSWER__READY);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__answer__ready)

/* `(sys__answer__wait answer:answer) -> any` — the computation's value, once the answer has it — the computation
 * parked on its own worker until then.
 * ⭐ IT LENDS THE VALUE OUT RATHER THAN TAKING IT: the answer keeps it, so a second reader is handed the same value —
 * ⚖ *"several readers of one answer"*.
 * ⭐⭐ NOT THERE YET, IT DOES NOT WAIT IN C (⚖ 2026-11-07 *"c opcodes do not wait but return and let the wait be done in
 * lisp"*, NN-158): a computation that may move is parked on the answer (▶ "A WAIT PARKED", `scheduler__impl.cuh`) — this
 * form left as it stands, the evaluator handing the computation to its own worker with the answer its gate, and the form
 * applied again there once the answer fills. ⛳ What may not move — the host's, one inside `compute_inline`, one whose
 * park found no room — waits where it stands, up to `SYS__COMPUTING_BASE__WAIT_NS` by the clock with a back-off, and a
 * value that never comes answers ANSR, an error, never nothing. */
static __device__ SYS__NOINLINE void sys_abi__answer__wait(sys__heap_node* base, uint64_t form) {
    if (sys__sublist__length(form) != 2ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY); return; }
    const sys__heap_node arg = sys__sublist__nth(form, 1ull);
    uint64_t fault_reason = 0ull;
    const uint64_t answer = sys_abi__answer__of(&arg, 1u, &fault_reason);
    if (answer == 0ull) { sys__opcodes__fails(form, fault_reason); return; }
    if (sys__answer__state(answer) != SYS__ANSWER__READY && sys__scheduler__zzpackage_may_park(base)) {
        sys__scheduler__zzpackage_park_on(answer);      /* ⛳ the form stays as it stands: the next worker applies it */
        return;
    }
    struct timespec since, now;
    sys_os__clock__read(&since);
    bool there = sys__answer__state(answer) == SYS__ANSWER__READY;
    uint64_t waited = 0ull;
    while (!there && waited <= SYS__COMPUTING_BASE__WAIT_NS) {
        sys__silicon__wait_cycles(SYS__COMPUTING_BASE__POLL_CYCLES);
        there = sys__answer__state(answer) == SYS__ANSWER__READY;
        sys_os__clock__read(&now);
        waited = (uint64_t)(now.tv_sec - since.tv_sec) * 1000000000ull + (uint64_t)now.tv_nsec - (uint64_t)since.tv_nsec;
    }
    if (!there) { sys__opcodes__fails(form, SYS__ANSWER__FAULT_RAN_OUT); return; }
    const sys__heap_node value = sys__answer__read(answer);   /* a hold handed over */
    sys__opcodes__becomes(form, &value);
    if (sys__heap_node__carries_reference(value.dtype) && value.args[0] != 0ull) (void)sys__heap_object__release(value.args[0]);
}
SYS__ENGINE__FORM__ENTRY(sys_abi__answer__wait)

/* Whether worker `cu` is idle: its base free, nothing on its queue, no step parked there. */
static __device__ inline bool sys__opcodes__zzprivate_idle(uint32_t cu) {
    const sys__heap_node* base = sys__computing_base__get(cu);
    if (base == 0 || sys__computing_base__status(base) != SYS__COMPUTING_BASE__FREE) return false;
    const uint64_t queue = sys__scheduler__queue(cu);
    if (queue != 0ull && sys__list__shared_length(queue) != 0ull) return false;
    return sys__scheduler__zzengine_parked(cu) == 0u;
}

/* `(sys__worker__wait_idle worker:int) -> truth` — `#t` once the worker is idle: its base free, its queue empty, nothing
 * parked there.
 * ⚖ 2026-11-11 *"it is for the worker idle because this is a system's call for probing the state of the
 * device, not to wait for compute results (where we have the wait_for_result method)"*: it hands no value over, and a
 * program collects what it asked for with `sys__answer__wait`. ⛳ IT WAITS WHERE IT STANDS — there is no answer to
 * park on — up to `SYS__COMPUTING_BASE__WAIT_NS` by the clock, and a worker still busy past it answers ANSR. ⛔ The worker
 * it runs on is refused, CBBS, as `sys__scheduler__add` refuses it: a worker waiting is never idle. */
static __device__ SYS__NOINLINE void sys_abi__worker__wait_idle(sys__heap_node* base, uint64_t form) {
    (void)base;
    if (sys__sublist__length(form) != 2ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY); return; }
    const sys__heap_node arg = sys__sublist__nth(form, 1ull);
    if (arg.dtype != SYS__KIND__VALUE_INT) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
    if (arg.args[0] >= (uint64_t)sys__silicon__launch_width()) {
        sys__opcodes__fails(form, SYS__COMPUTING_BASE__FAULT_NO_WORKER);
        return;
    }
    const uint32_t cu = (uint32_t)arg.args[0];
    if (cu == (uint32_t)sys__silicon__worker_id()) { sys__opcodes__fails(form, SYS__COMPUTING_BASE__FAULT_BUSY); return; }
    struct timespec since, now;
    sys_os__clock__read(&since);
    bool idle = sys__opcodes__zzprivate_idle(cu);
    uint64_t waited = 0ull;
    while (!idle && waited <= SYS__COMPUTING_BASE__WAIT_NS) {
        sys__silicon__wait_cycles(SYS__COMPUTING_BASE__POLL_CYCLES);
        idle = sys__opcodes__zzprivate_idle(cu);
        sys_os__clock__read(&now);
        waited = (uint64_t)(now.tv_sec - since.tv_sec) * 1000000000ull + (uint64_t)now.tv_nsec - (uint64_t)since.tv_nsec;
    }
    if (!idle) { sys__opcodes__fails(form, SYS__ANSWER__FAULT_RAN_OUT); return; }
    const sys__heap_node yes = sys__opcodes__truth(true);
    sys__opcodes__becomes(form, &yes);
}
SYS__ENGINE__FORM__ENTRY(sys_abi__worker__wait_idle)

/* ── THE DICTIONARY'S THREE DOORS ────────────────────────────────────────────────────────────────────── */

/* The key a door looks up: a name by the symbol it spells, however the cell carries it — a quoted name's number where the
 * environment's width reaches it, its interned string where not, or a string a program made — so a key put in one
 * environment, or read from a JSON text (▶ `cpu/json.cuh`), is the same key in every other; anything else as
 * `sys__dictionary__zzpackage_key_of` makes it. */
static __device__ inline sys__heap_node sys_abi__dictionary__zzprivate_key(const sys__heap_node* cell) {
    const bool spelled = cell->dtype == SYS__KIND__QUOTED_STRING_NAME
                      || (cell->dtype == SYS__KIND__OBJECT_REFERENCE && sys__string__is(cell->args[0]));
    if (!spelled && cell->dtype != SYS__KIND__QUOTED_NAME) return sys__dictionary__zzpackage_key_of(cell);
    /* ⛳ A NAME'S CELL BUILT AFRESH, every word past its number zero: the comparator reads them all (▶ `key_of`) */
    const uint64_t symbol = !spelled ? cell->args[0]
                          : sys__symbol__intern(sys__string__bytes(cell->args[0]), sys__string__length(cell->args[0]), 0);
    if (symbol == SYS__SYMBOL__NONE) return sys__dictionary__zzpackage_key_of(cell);
    sys__heap_node key = sys__heap_node__nothing();
    key.dtype = SYS__KIND__QUOTED_NAME; key.num_args = 0u; key.op_code = 0ull;
    key.args[0] = symbol;
    for (uint32_t i = 1u; i < 6u; ++i) key.args[i] = 0ull;
    return key;
}

/* `(sys__dictionary__put dict:dictionary key:any value:any) -> truth` — insert the key value pair in the specified
 * dictionary: `#t` when it went in, `#f` on a sealed dictionary or a heap with no room, each raising its own fault. */
static __device__ sys__heap_node sys_abi__dictionary__put(const sys__heap_node* argv, unsigned argc,
                                                               sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__dictionary__is(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const sys__heap_node key = sys_abi__dictionary__zzprivate_key(&argv[1]);
    return sys__opcodes__truth(sys__dictionary__put(argv[0].args[0], &key, &argv[2]));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__dictionary__put)

/* `(sys__dictionary__get dict:dictionary key:any) -> any` — the key's value, or nothing when the key is not there.
 * ⛳ ABSENT IS A VALUE, NOT AN ERROR: asking a table about a key it does not hold is an ordinary question,
 * and a dispatch that falls through to a default needs exactly that. ⛔ A first argument that is not a
 * dictionary still refuses — that is a mistake in the program, not a fact about the table. */
static __device__ sys__heap_node sys_abi__dictionary__get(const sys__heap_node* argv, unsigned argc,
                                                               sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__dictionary__is(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const sys__heap_node key = sys_abi__dictionary__zzprivate_key(&argv[1]);
    return sys__dictionary__get(argv[0].args[0], &key);   /* held; the bridge gives the hold back */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__dictionary__get)

/* `(sys__dictionary__has dict:dictionary key:any) -> truth` — #t where the key holds a value (a value other than
 * nothing): a program asks before it reads a config's optional key, as Python's `.get(key, default)` does.
 * ⛔ A first argument that is not a dictionary refuses, as `get` refuses it. */
static __device__ sys__heap_node sys_abi__dictionary__has(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__dictionary__is(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const sys__heap_node key = sys_abi__dictionary__zzprivate_key(&argv[1]);
    const sys__heap_node value = sys__dictionary__get(argv[0].args[0], &key);
    const bool held = value.dtype != SYS__KIND__VALUE_NULL;
    if (sys__heap_node__carries_reference(value.dtype)) (void)sys__heap_object__release(value.args[0]);
    return sys__opcodes__truth(held);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__dictionary__has)

/* `(sys__dictionary__remove dict:dictionary key:any) -> truth` — the key taken out: `#t` when it held a value, `#f`
 * when it held none or the dictionary is sealed (which raises).
 * A key taken out is gone from what the readers read at once, and from the leaves as they are next written (▶
 * `cpu/dictionary.cuh`, "WHAT A WRITE CLEARS"). */
static __device__ sys__heap_node sys_abi__dictionary__remove(const sys__heap_node* argv, unsigned argc,
                                                                  sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__dictionary__is(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const sys__heap_node key = sys_abi__dictionary__zzprivate_key(&argv[1]);
    return sys__opcodes__truth(sys__dictionary__remove(argv[0].args[0], &key));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__dictionary__remove)

/* `(sys__node_array__length array:array) -> int` — how many elements the array holds: a JSON array's (▶
 * `sys__json__parse`), a list of matrices a program made. Anything but a node array refused (TYPE). */
static __device__ sys__heap_node sys_abi__node_array__length(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__node_array__is(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node count = sys__heap_node__nothing();
    count.dtype = SYS__KIND__VALUE_INT; count.num_args = 0u; count.op_code = 0ull;
    count.args[0] = sys__node_array__length(argv[0].args[0]);
    return count;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__node_array__length)

/* `(sys__node_array__get array:array i:int) -> any` — element `i`, by value, a hold taken for the program.
 * ⛳ A GET TAKES A HOLD, per the array's own
 * rule, and the bridge gives the verb's back once the form has taken its own. ⛔ An index past the end
 * refuses: an array's length is fixed, so asking past it is a mistake in the program. */
static __device__ sys__heap_node sys_abi__node_array__get(const sys__heap_node* argv, unsigned argc,
                                                                sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__node_array__is(argv[0].args[0])
     || argv[1].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[1].args[0] >= sys__node_array__length(argv[0].args[0]))
        return sys__engine__abi__error(SYS__NODE_ARRAY__FAULT_RANGE);
    return sys__node_array__get(argv[0].args[0], argv[1].args[0]);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__node_array__get)

/* `(sys__node_array__set array:array i:int value:any) -> any` — `value` stored as element `i`, the array taking its own
 * hold and letting go of what was there; `value` answered.
 * ⛳ THE ARRAY TAKES ITS OWN HOLD on what it stores and
 * gives up the one on what was there (`sys__node_array__set`), so a program can fill a table and let go of
 * everything it made along the way. ⛔ An index past the end refuses, as the read does. */
static __device__ sys__heap_node sys_abi__node_array__set(const sys__heap_node* argv, unsigned argc,
                                                                sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__node_array__is(argv[0].args[0])
     || argv[1].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[1].args[0] >= sys__node_array__length(argv[0].args[0]))
        return sys__engine__abi__error(SYS__NODE_ARRAY__FAULT_RANGE);
    if (!sys__node_array__set(argv[0].args[0], argv[1].args[0], &argv[2]))
        return sys__engine__abi__error(SYS__NODE_ARRAY__FAULT_RANGE);
    return sys__node_array__get(argv[0].args[0], argv[1].args[0]);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__node_array__set)

/* `(sys__node_array__of value…) -> array` — a node array holding its arguments' values in order, one to twelve of them:
 * the language's list word (⚖ 2026-12-21 *"yes sys__node_array__of"*). The arguments are evaluated as any verb's are, so
 * `(sys__node_array__of x Wq q)` holds the buffers `x`, `Wq` and `q` name, not their names; a node array of node arrays
 * is a list of lists. Fixed once made, read by position (`sys__node_array__get`), as every table is. The array takes its
 * own hold on each value. */
static __device__ sys__heap_node sys_abi__node_array__of(const sys__heap_node* argv, unsigned argc,
                                                               sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc == 0u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const uint64_t array = sys__node_array__create(argc);
    if (array == 0ull) return sys__heap_node__nothing();             /* the making already raised */
    for (unsigned i = 0u; i < argc; ++i) {
        if (!sys__node_array__set(array, i, &argv[i])) {
            (void)sys__heap_object__release(array);
            return sys__engine__abi__error(SYS__NODE_ARRAY__FAULT_RANGE);
        }
    }
    return sys__heap_object__reference_to(array);                  /* the making's hold, the verb's to answer */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__node_array__of)

/* `(sys__node_array__of_list 'values:form) -> array` — a node array holding the values of the quoted list's elements in
 * order, each evaluated where the call stands, any number of them: a table longer than a verb's twelve operands made in
 * one call (⚖ 2026-12-23 *"yes to all"*, the starting sheet §8b.5). An element's error is the answer.
 * ⭐ ONE FORM, AS `while` IS: handed its own form with the quoted list, it keeps the list's picture where the list stood
 * and lays the list's elements after it to run — a sub-form frozen, as a thawed form's are — so the scan evaluates each
 * in order and hands the form back with their values; then the form becomes the array of them.
 * ```
 *   (of_list '(a (f x) 3))        first entry: the picture kept, a, (f x) and 3 laid on the end
 *   (of_list <picture> A F 3)     the values: the array (A F 3)
 * ```
 * ⛔ A QUOTED LIST, NOT EMPTY — anything else refused (TYPE); an empty list has no picture. */
static __device__ SYS__NOINLINE void sys_abi__node_array__of_list(sys__heap_node* base, uint64_t form) {
    (void)base;
    const uint64_t n = sys__sublist__length(form);
    if (n < 2ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY); return; }
    const sys__heap_node list = sys__sublist__nth(form, 1ull);
    if (n == 2ull) {
        uint64_t picture = 0ull;
        if (list.dtype == SYS__KIND__QUOTED_LIST) {
            picture = sys__sublist__deep_copy_to_node_array(list.args[0]);
        } else if (list.dtype == SYS__KIND__QUOTED_ARRAY) {
            picture = list.args[0];
            (void)sys__heap_object__retain(picture);
        }
        if (picture == 0ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
        const uint64_t run = sys__list__thaw_running(picture);
        if (run == 0ull) {
            (void)sys__heap_object__release(picture);
            sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE);
            return;
        }
        sys__heap_node kept;
        kept.dtype = SYS__KIND__QUOTED_ARRAY; kept.num_args = 0u; kept.op_code = 0ull; kept.args[0] = picture;
        (void)sys__sublist__replace(form, 1ull, &kept);
        (void)sys__heap_object__release(picture);            /* the cell holds it now */
        bool laid = true;
        sys__list_walk walk;
        if (sys__sublist__walk(run, 0ull, &walk)) {
            for (sys__heap_node* cell = sys__list__walk_cell(&walk); laid && cell != 0;
                 sys__list__walk_step(&walk), cell = sys__list__walk_cell(&walk))
                laid = sys__sublist__append(form, cell);
        }
        (void)sys__heap_object__release(run);                /* the form holds what it laid */
        if (!laid) sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY);
        return;
    }
    if (list.dtype != SYS__KIND__QUOTED_ARRAY) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
    const uint64_t array = sys__node_array__create(n - 2ull);
    if (array == 0ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY); return; }
    sys__heap_node answer = sys__heap_object__reference_to(array);   /* the making's hold, or an element's error's */
    for (uint64_t i = 2ull; i < n; ++i) {
        const sys__heap_node value = sys__sublist__nth(form, i);
        if (value.dtype == SYS__KIND__OBJECT_REFERENCE && sys__error__is(value.args[0])) {
            (void)sys__heap_object__retain(value.args[0]);
            (void)sys__heap_object__release(array);
            answer = value;
            break;
        }
        if (!sys__node_array__set(array, i - 2ull, &value)) {
            (void)sys__heap_object__release(array);
            sys__opcodes__fails(form, SYS__NODE_ARRAY__FAULT_RANGE);
            return;
        }
    }
    sys__opcodes__becomes(form, &answer);
    (void)sys__heap_object__release(answer.args[0]);         /* the form holds it now */
}
SYS__ENGINE__FORM__ENTRY(sys_abi__node_array__of_list)

#define SYS__FILE__PATH_MAX 4096u
/* `(sys__file__open 'path:name [through_cache:truth]) -> int` — a read-only handle on the file, never zero; the worker's
 * family opens it and later reads from it — only under a folder the boot named (the model folder, the experts' folders, a
 * workspace where the boot has one), the path resolved first, every `..` and link followed. A read of whole pages goes
 * past the system's cache, straight from the drive (▶ `silicon/file.cuh`); with `through_cache` #t every read goes
 * through it — a load that reads a pack once, which the cache may already hold (v4 part 3, M4: ⛳ MEASURED, the 27B's
 * program load read its 12 GB past a warm cache in 53 s, ▶ measurements/2026-12-24_part3_m4b_node03.md).
 * The path is a quoted name — spelled out as its string when it is too long to travel as a number, and looked up when
 * it travels as one. The worker's family opens the path as resolved, so a link changed after the check reaches nothing
 * new: its `sys__file__read` is what later puts the bytes in its memory. A path outside every folder named, or no
 * folder named, refused (SFFN); a file not there, or one the system would not open (SFOP). */
static __device__ sys__heap_node sys_abi__file__open(const sys__heap_node* argv, unsigned argc,
                                                                sys__engine__ctx* ctx) {
    if (argc != 1u && argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argc == 2u && argv[1].dtype != SYS__KIND__VALUE_TRUE && argv[1].dtype != SYS__KIND__VALUE_FALSE)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const bool through_cache = argc == 2u && argv[1].dtype == SYS__KIND__VALUE_TRUE;
    sys__heap_node spelled = sys__heap_node__nothing();
    uint64_t string = 0ull;
    if (argv[0].dtype == SYS__KIND__QUOTED_STRING_NAME) {
        string = argv[0].args[0];
    } else if (argv[0].dtype == SYS__KIND__QUOTED_NAME) {
        spelled = sys__symbol__name(argv[0].args[0]);           /* held; given back below */
        string = spelled.dtype == SYS__KIND__OBJECT_REFERENCE ? spelled.args[0] : 0ull;
    }
    char path[SYS__FILE__PATH_MAX];
    const bool named = string != 0ull && sys__string__is(string) && sys__string__length(string) < SYS__FILE__PATH_MAX;
    if (named) {
        const uint64_t n = sys__string__length(string);
        const uint8_t* bytes = sys__string__bytes(string);
        for (uint64_t i = 0ull; i < n; ++i) path[i] = (char)bytes[i];
        path[n] = '\0';
    }
    if (sys__heap_node__carries_reference(spelled.dtype)) (void)sys__heap_object__release(spelled.args[0]);
    if (!named) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    /* ⭐ INSIDE A FOLDER THE BOOT NAMED, as a write must be (▶ `file_roots.cuh`): a folder not there is a file not there */
    char target[SYS_BASE__FILE__PATH_MAX];
    const uint64_t fenced = sys_base__file__target(path, target);
    if (fenced == SYS__FILE__FAULT_FENCED) return sys__engine__abi__error(SYS__FILE__FAULT_FENCED);
    if (fenced != 0ull) return sys__engine__abi__error(SYS__FILE__FAULT_OPEN);
    uint64_t handle = 0ull;
    if (!sys__file__open(ctx->family, target, &handle)) return sys__engine__abi__error(SYS__FILE__FAULT_OPEN);
    /* through the cache: the direct descriptor, the handle's high half, closed and the half left zero, so every read is
     * the ordinary descriptor's */
    if (through_cache && (handle >> 32) != 0ull) {
        sys_os__file__close((int)(handle >> 32) - 1);
        handle &= 0xFFFFFFFFull;
    }
    /* ⭐ ON THE LIST OF HANDLES A PROGRAM HOLDS, so a word handed one asks whether it was answered here (▶ file_handles.cuh) */
    if (!sys_base__file__issue(handle)) {
        sys__file__close(ctx->family, handle);
        return sys__engine__abi__error(SYS__FILE__FAULT_OPEN);
    }
    sys__heap_node answer = sys__heap_node__nothing();
    answer.dtype = SYS__KIND__VALUE_INT; answer.args[0] = handle;
    return answer;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__file__open)

/* `(sys__file__close handle:int) -> nothing` — the handle closed; a number no open answered, or one closed already, refused
 * (OPCT). */
static __device__ sys__heap_node sys_abi__file__close(const sys__heap_node* argv, unsigned argc,
                                                                 sys__engine__ctx* ctx) {
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || !sys_base__file__withdraw(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);           /* a handle no open answered, or closed */
    sys__file__close(ctx->family, argv[0].args[0]);
    return sys__heap_node__nothing();
}
SYS__ENGINE__ABI__ENTRY(sys_abi__file__close)

/* `(sys__worker__id) -> int` — the worker this computation runs on, its index in the computing base. */
static __device__ sys__heap_node sys_abi__worker__id(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)argv; (void)ctx;
    if (argc != 0u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    sys__heap_node n = sys__heap_node__nothing();
    n.dtype = SYS__KIND__VALUE_INT; n.args[0] = (uint64_t)sys__silicon__worker();
    return n;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__worker__id)

/* ── ⭐ THE MANUAL MODE (▶ `garbage_collection__header.cuh`) ─────────────────────────────────────────────────
 * `(sys__garbage_collection__manual on:truth) -> truth` — the manual mode on — this thread's teardowns wait — or off,
 * which collects what waits; the mode it replaced.
 * ⛔ Anything but #t or #f is refused, as `if` refuses a
 *   test that is neither: a number read as off would be a switch that silently does nothing. */
static __device__ sys__heap_node sys_abi__garbage_collection__manual(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_TRUE && argv[0].dtype != SYS__KIND__VALUE_FALSE)
        return sys__engine__abi__error(SYS__GARBAGE_COLLECTION__FAULT_TRUTH);
    return sys__opcodes__truth(sys__garbage_collection__manual(argv[0].dtype == SYS__KIND__VALUE_TRUE));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__garbage_collection__manual)

/* `(sys__garbage_collection__collect) -> truth` — trigger a garbage collection of everything waiting on this thread's
 * garbage disposal worklist — in the manual mode (`sys__garbage_collection__manual #t`) it is done this way, where the
 * automatic mode deletes the garbage as it comes; `#t` in both. */
static __device__ sys__heap_node sys_abi__garbage_collection__collect(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)argv; (void)ctx;
    if (argc != 0u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    sys__garbage_collection__collect();
    return sys__opcodes__truth(true);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__garbage_collection__collect)

/* `(sys__release_defer__release_queue) -> int` — a card's verbs' deferred holds (▶ `sys__release_defer`,
 * `garbage_collection__header.cuh`): the worker's pending list released once its card has reached its step (the thread
 * yields while it waits; the card is never stopped), then its current list cut into the pending slot under a newly marked
 * step; answers how many references the cut took. A program calls it once a token and once a prompt's chunk. */
static __device__ sys__heap_node sys_abi__release_defer__release_queue(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)argv; (void)ctx;
    if (argc != 0u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    sys__heap_node count;
    count.dtype = SYS__KIND__VALUE_INT; count.num_args = 0u; count.op_code = 0ull;
    count.args[0] = sys__release_defer__release_queue();
    return count;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__release_defer__release_queue)

/* ── ⭐ A LIST SEVERAL WORKERS SHARE, AND THE SCHEDULER (▶ `list__header.cuh`, `scheduler__header.cuh`) ────────────
 * A list arrives as the datum it is — `QUOTED_LIST`, as a constructor answers it — or as any cell naming one; what
 * is checked is what the offset names. */
static __device__ inline bool sys__opcodes__zzprivate_names_list(const sys__heap_node* cell) {
    return sys__heap_node__carries_reference(cell->dtype) && sys__sublist__is(cell->args[0]);
}

/* `(sys__list__shared_append list:list value:any) -> truth` — append the value after the list's last one, locking the
 * list while it does. */
static __device__ sys__heap_node sys_abi__list__shared_append(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__opcodes__zzprivate_names_list(&argv[0])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__list__shared_append(argv[0].args[0], &argv[1]) ? sys__opcodes__truth(true)
                                                               : sys__engine__abi__error(SYS__LIST__FAULT_NOT_PUT);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__list__shared_append)

/* `(sys__list__shared_take list:list) -> any` — remove the first value from the list and return it, its hold the
 * program's — `nil` when the list is empty. */
static __device__ sys__heap_node sys_abi__list__shared_take(const sys__heap_node* argv, unsigned argc,
                                                                      sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__opcodes__zzprivate_names_list(&argv[0])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__list__shared_take(argv[0].args[0]);           /* ⛳ a hold handed over; the bridge gives it back */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__list__shared_take)

/* `(sys__list__shared_length list:list) -> int` — how many values the list holds, now. */
static __device__ sys__heap_node sys_abi__list__shared_length(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys__opcodes__zzprivate_names_list(&argv[0])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node n = sys__heap_node__nothing();
    n.dtype = SYS__KIND__VALUE_INT; n.args[0] = sys__list__shared_length(argv[0].args[0]);
    return n;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__list__shared_length)

/* `(sys__scheduler__continue worker:int names:array program:array [waits:form]) -> truth` — end this step and go on as
 * `program`, a closure form, on the worker, reading `names` as its closure starter bindings: its value fills the same
 * answer this computation was asked for, so the caller never knows the work moved; with `waits` it is parked on that
 * worker until every answer those names hold is filled, and reads them as their values — where
 * `sys__scheduler__continue_on` moves this same program as it stands.
 * With a list of names, once every answer they mean here is filled: the worker parks it
 * until then and runs what is behind it, and the step finds the names bound to what their answers came to —
 * ⚖ 2026-11-05 *"(sys__scheduler__continue card names second_half '(ra rb)) and names also contains the references to
 * ra and rb as bindings in this way, it is the environment both for ra and rb and for second_half"*. This step's value
 * is dropped: the next step fills the answer, or continues in its turn.
 * ⛔ A STEP CONTINUES ONCE; asked again, or on a base with no answer to fill, it is refused — and so is a name that means
 * no answer here (ANSN), or one nobody asked into (SCNA). */
static __device__ sys__heap_node sys_abi__scheduler__continue(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    if (argc != 3u && argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const bool own = argv[1].dtype == SYS__KIND__VALUE_INT && argv[1].args[0] == 0ull;
    if (argv[0].dtype != SYS__KIND__VALUE_INT
     || (!own && (!sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])))
     || !sys__heap_node__carries_reference(argv[2].dtype) || !sys__node_array__is(argv[2].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[0].args[0] >= (uint64_t)sys__silicon__launch_width())
        return sys__engine__abi__error(SYS__COMPUTING_BASE__FAULT_NO_WORKER);
    if (ctx == 0 || ctx->base == 0) return sys__engine__abi__error(SYS__SCHEDULER__FAULT_NOT_QUEUED);
    uint64_t gate = 0ull;
    if (argc == 4u && argv[3].dtype != SYS__KIND__VALUE_NULL) {
        if (argv[3].dtype != SYS__KIND__QUOTED_LIST || argv[3].args[0] == 0ull)
            return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
        /* ⭐ THE GATE IS THE NAMES AND WHAT THEY MEAN HERE, pairs in one array the request holds: what the step waits for,
         *   and what its environment binds once it runs. */
        const uint64_t list = argv[3].args[0], n = sys__sublist__length(list);
        const uint64_t env = ctx->base->args[SYS__COMPUTING_BASE__BINDINGS];
        gate = n != 0ull ? sys__node_array__create(2ull * n) : 0ull;
        if (n != 0ull && gate == 0ull) return sys__engine__abi__error(SYS__SCHEDULER__FAULT_NOT_QUEUED);
        for (uint64_t i = 0ull; i < n; ++i) {
            sys__heap_node name = sys__sublist__nth(list, i);
            /* ⛳ A NAME MENTIONED READS AS THE SAME NAME QUOTED: the list arrives unevaluated, and the binding wants the name. */
            if (name.dtype == SYS__KIND__BINDING_REFERENCE)        name.dtype = SYS__KIND__QUOTED_NAME;
            if (name.dtype == SYS__KIND__STRING_BINDING_REFERENCE) name.dtype = SYS__KIND__QUOTED_STRING_NAME;
            uint64_t fault_reason = 0ull;
            if (!sys__closure_bindings__numbered(name.dtype) && !sys__closure_bindings__spelled(name.dtype)) fault_reason = SYS__CLOSURE_BINDINGS__FAULT_NOT_NAME;
            const sys__heap_node means = fault_reason == 0ull ? sys__closure_bindings__get(env, &name) : sys__heap_node__nothing();
            if (fault_reason == 0ull && (!sys__heap_node__carries_reference(means.dtype) || !sys__answer__is(means.args[0])))
                fault_reason = SYS__ANSWER__FAULT_KIND;
            if (fault_reason == 0ull && sys__answer__state(means.args[0]) == SYS__ANSWER__EMPTY) fault_reason = SYS__SCHEDULER__FAULT_NOT_ASKED;
            if (fault_reason == 0ull && (!sys__node_array__set(gate, 2ull * i, &name) || !sys__node_array__set(gate, 2ull * i + 1ull, &means)))
                fault_reason = SYS__SCHEDULER__FAULT_NOT_QUEUED;
            if (sys__heap_node__carries_reference(means.dtype) && means.args[0] != 0ull) (void)sys__heap_object__release(means.args[0]);
            if (fault_reason != 0ull) {
                (void)sys__heap_object__release(gate);
                return sys__engine__abi__error(fault_reason);
            }
        }
    }
    const bool went = sys__scheduler__continue(ctx->base, (uint32_t)argv[0].args[0], own ? 0ull : argv[1].args[0],
                                               argv[2].args[0], gate);
    if (gate != 0ull) (void)sys__heap_object__release(gate);          /* the queue holds its own */
    return went ? sys__opcodes__truth(true) : sys__engine__abi__error(SYS__SCHEDULER__FAULT_NOT_QUEUED);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__scheduler__continue)

/* `(sys__scheduler__continue_on worker:int) -> truth` — move this computation to the worker — its environment and its
 * program as it stands — to go on there from the next form, into the same answer.
 * Its own worker among them: there it goes to the back of the queue, behind what came before it. ⚖ 2026-11-06 *"actually
 * program should be non specified in
 * the code, it has to be itself so it has to be (sys__scheduler__continue_on cu) and the bindings and the program are
 * implicit. this guarantees no double live bindings"*.
 * ⛔ ONLY A COMPUTATION'S OWN ENVIRONMENT MOVES — the one its worker built over the names it was asked with. The host's,
 * or one a `continue` in its own names shares with a step on another worker, is refused (SCSH); so is a step that went
 * on already, or a base with no answer to fill (SCNQ). */
static __device__ sys__heap_node sys_abi__scheduler__continue_on(const sys__heap_node* argv, unsigned argc,
                                                                           sys__engine__ctx* ctx) {
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[0].args[0] >= (uint64_t)sys__silicon__launch_width())
        return sys__engine__abi__error(SYS__COMPUTING_BASE__FAULT_NO_WORKER);
    if (ctx == 0 || ctx->base == 0) return sys__engine__abi__error(SYS__SCHEDULER__FAULT_NOT_QUEUED);
    if (!sys__closure_bindings__zzpackage_alone(ctx->base->args[SYS__COMPUTING_BASE__BINDINGS]))
        return sys__engine__abi__error(SYS__SCHEDULER__FAULT_SHARED);
    return sys__scheduler__continue_on(ctx->base, (uint32_t)argv[0].args[0])
         ? sys__opcodes__truth(true) : sys__engine__abi__error(SYS__SCHEDULER__FAULT_NOT_QUEUED);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__scheduler__continue_on)

/* `(sys__scheduler__pid) -> int` — the process this computation is of — its request's, inherited by everything it asks
 * — or 0 where no request runs. */
static __device__ sys__heap_node sys_abi__scheduler__pid(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    (void)argv; (void)ctx;
    if (argc != 0u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    sys__heap_node n;
    n.dtype = SYS__KIND__VALUE_INT; n.num_args = 0u; n.op_code = 0ull; n.args[0] = sys__scheduler__pid();
    return n;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__scheduler__pid)

/* `(sys__scheduler__kill pid:int) -> int` — the process killed: its requests taken off the queues, each answer filled
 * with SCKL, and its steps ended at their next move; how many requests it took.
 * Nothing it did is undone. ⛔ A process is a positive integer: anything else is refused, OPCT. A computation may kill
 * its own. */
static __device__ sys__heap_node sys_abi__scheduler__kill(const sys__heap_node* argv, unsigned argc,
                                                                    sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || argv[0].args[0] == 0ull || argv[0].args[0] > 0xFFFFFFFFull)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node n;
    n.dtype = SYS__KIND__VALUE_INT; n.num_args = 0u; n.op_code = 0ull; n.args[0] = sys__scheduler__kill(argv[0].args[0]);
    return n;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__scheduler__kill)

/* `(sys__scheduler__preemptive) -> truth` — whether a spent slice may give this computation's worker up: `#f` inside
 * `sys__scheduler__compute_inline`.
 * The slice itself is the machine's, said at its boot, and off by default. */
static __device__ sys__heap_node sys_abi__scheduler__preemptive(const sys__heap_node* argv, unsigned argc,
                                                                          sys__engine__ctx* ctx) {
    (void)argv; (void)ctx;
    if (argc != 0u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    return sys__opcodes__truth(sys__scheduler__preemptive());
}
SYS__ENGINE__ABI__ENTRY(sys_abi__scheduler__preemptive)

/* `(sys__scheduler__stop pid:int) -> truth` — the process asked to stop at the token it is on, read by its program with
 * `sys__scheduler__stopped`; its requests run on.
 * ⛔ A process is a positive integer: anything else is refused, OPCT. */
static __device__ sys__heap_node sys_abi__scheduler__stop(const sys__heap_node* argv, unsigned argc,
                                                                    sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || argv[0].args[0] == 0ull || argv[0].args[0] > 0xFFFFFFFFull)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__opcodes__truth(sys__scheduler__stop(argv[0].args[0]));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__scheduler__stop)

/* `(sys__scheduler__stopped) -> truth` — `#t` once this computation's process has been asked to stop, or killed. */
static __device__ sys__heap_node sys_abi__scheduler__stopped(const sys__heap_node* argv, unsigned argc,
                                                                       sys__engine__ctx* ctx) {
    (void)argv; (void)ctx;
    if (argc != 0u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    return sys__opcodes__truth(sys__scheduler__stopped());
}
SYS__ENGINE__ABI__ENTRY(sys_abi__scheduler__stopped)

/* ── A CARD'S LANDING PAD's words are the memory words' (▶ `memory__abi.cuh`): a pad is over a region. ── */


/* `(sys__package__init 'inits:form) -> truth` — the language's own package stood up — its call in the list of inits the
 * boot evaluates.
 * ⛳ THE ARGUMENT IS CHECKED THOUGH NOTHING IS DONE WITH IT, because the refusal is what says this call
 * was built the way every other init's is — in the one package guaranteed to be in every list.
 * ⭐ ONE THING TO DO, AND IT IS THE ONE THING THE MACHINE NEEDS A HEAP FOR. This call is being evaluated,
 * so the heap, the register, the workers and the evaluator are all standing. The symbol tables are
 * dictionaries, so they can only be made once there is a heap — and every other package's init may want
 * a name looked up, which is why theirs wait for this one.
 * ⛔ THE FAULT CODES ARE THE PACKAGE'S, not the opcodes' — a package's init refuses in its own
 * vocabulary. */
static __device__ sys__heap_node sys_abi__package__init(const sys__heap_node* argv,
                                                                   unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__PACKAGE__FAULT_ARITY);
    /* ⛳ IT ARRIVES QUOTED, because an object reference naming a list is something the scan REDUCES. */
    if (argv[0].dtype != SYS__KIND__QUOTED_LIST || argv[0].args[0] == 0ull)
        return sys__engine__abi__error(SYS__PACKAGE__FAULT_LIST);
    if (!sys__symbol__zzpackage_stand_up()) return sys__engine__abi__error(SYS__SYMBOL__FAULT_NO_TABLE);
    /* The scheduler's queues, one each a worker, now that there is a heap to make them in. */
    if (!sys__scheduler__zzpackage_stand_up()) return sys__engine__abi__error(SYS__SCHEDULER__FAULT_NOT_UP);
    return sys__heap_node__nothing();
}
SYS__ENGINE__ABI__ENTRY(sys_abi__package__init)

/* The string a quoted name spells — `*held` set where it came with a hold the caller gives back — or 0 for a cell that is
 * no quoted name. */
static __device__ inline uint64_t sys__opcodes__zzprivate_name_string(const sys__heap_node* cell, bool* held) {
    *held = false;
    if (cell->dtype == SYS__KIND__QUOTED_STRING_NAME) return cell->args[0];
    if (cell->dtype != SYS__KIND__QUOTED_NAME) return 0ull;
    const sys__heap_node spelled = sys__symbol__name(cell->args[0]);
    if (spelled.dtype != SYS__KIND__OBJECT_REFERENCE) return 0ull;
    *held = true;
    return spelled.args[0];
}

/* One package of the engine's list, compared with the name asked about. */
#define SYS__OPCODES__ZZPRIVATE_PACKAGE_IS(id, name, spelling) \
    has = has || sys__string__holds(string, (const uint8_t*)(spelling), sizeof(spelling) - 1u);

/* `(sys__package__has 'name:name) -> truth` — whether this engine was built with the package the name spells: `#t` for
 * one of its packages, `#f` for any other name; anything but a quoted name refused (TYPE). ⚖ 2026-12-04 *"go with the
 * sys verb"*: a model's program keeps its composition of nn's verbs as a quoted list beside the package's verbs, and
 * asks this to choose — the package's verbs where the engine has them, the slower generic path where it does not. */
static __device__ sys__heap_node sys_abi__package__has(const sys__heap_node* argv, unsigned argc,
                                                                  sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    bool held = false;
    const uint64_t string = sys__opcodes__zzprivate_name_string(&argv[0], &held);
    if (string == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    bool has = false;
    PACKAGE_LIST(SYS__OPCODES__ZZPRIVATE_PACKAGE_IS)
    if (held) (void)sys__heap_object__release(string);
    return sys__opcodes__truth(has);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__package__has)
#undef SYS__OPCODES__ZZPRIVATE_PACKAGE_IS

/* `(sys__closure_bindings__has env:env 'name:name) -> truth` — whether the name is bound in the specified environment, in any of
 * its scopes: a `defun`'s procedure, a `define`'s or a `let`'s value. A verb is no binding, and answers `#f` here — ▶
 * `sys__verb__has`. ⚖ 2026-12-04 *"add both"*: a program asks it before it calls what another part of it may not have
 * defined. Anything but a quoted name refused (TYPE). */
static __device__ sys__heap_node sys_abi__closure_bindings__has(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[1].dtype != SYS__KIND__QUOTED_NAME && argv[1].dtype != SYS__KIND__QUOTED_STRING_NAME)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    /* ⛳ 0 FOR THE ENVIRONMENT IS THE ONE THIS COMPUTATION RUNS IN — ▶ `sys__closure_bindings__zzpackage_named` */
    return sys__opcodes__truth(sys__closure_bindings__bound(sys__closure_bindings__zzpackage_named(ctx->base, argv[0].args[0]), &argv[1]));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__closure_bindings__has)

/* Every package's verbs, each compared with the name asked about — the rows the engine's own table of words is gathered
 * from (`engine/abi/vocabulary.cuh`), every package's contract included before any package's code. */
#define SYS__OPCODES__ZZPRIVATE_VERB_IS(PKG, BASE, SPELLING, APPLY, NAME, ...) \
    has = has || sys__string__holds(string, (const uint8_t*)(SPELLING), sizeof(SPELLING) - 1u);
#define SYS__OPCODES__ZZPRIVATE_VERB_GATHER(ID, NAME, ...) NAME##__LANGUAGE_CONTRACT__VERBS(SYS__OPCODES__ZZPRIVATE_VERB_IS, NAME)

/* `(sys__verb__has 'name:name) -> truth` — whether this engine has a verb of the name, in any of its packages: finer
 * than `sys__package__has`, for an engine built with an older version of a package that lacks a newer verb. ⚖ 2026-12-04
 * *"add both"*. A procedure a program defined is no verb, and answers `#f` here — ▶ `sys__closure_bindings__has`. Anything but a
 * quoted name refused (TYPE). */
static __device__ sys__heap_node sys_abi__verb__has(const sys__heap_node* argv, unsigned argc,
                                                               sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    bool held = false;
    const uint64_t string = sys__opcodes__zzprivate_name_string(&argv[0], &held);
    if (string == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    bool has = false;
    PACKAGE_LIST(SYS__OPCODES__ZZPRIVATE_VERB_GATHER)
    if (held) (void)sys__heap_object__release(string);
    return sys__opcodes__truth(has);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__verb__has)

/* `(sys__error__is value:any) -> truth` — #t when the value is an error, #f for any other value — a number, a truth, a
 * name, a reference of another kind — and it never raises. ⚖ 2026-12-10 *"add (sys__error__is value)"*: an error is a
 * value and every verb refuses one given it with a fault of its own, which the fault channel's one word then holds instead
 * of the first; a program asks this after a step that may have failed, and stops there with the error, its word kept —
 * nn's generics between their conversions and their typed words (▶ nn's `init.lisp`). */
static __device__ sys__heap_node sys_abi__error__is(const sys__heap_node* argv, unsigned argc,
                                                               sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    return sys__opcodes__truth(sys__heap_node__carries_reference(argv[0].dtype) && sys__error__is(argv[0].args[0]));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__error__is)

/* The string a part spells: a string's own, or a quoted name's — held where it had to be fetched. 0 for anything else. */
static __device__ inline uint64_t sys__opcodes__zzprivate_text_of(const sys__heap_node* part, bool* held) {
    *held = false;
    if (part->dtype == SYS__KIND__OBJECT_REFERENCE && sys__string__is(part->args[0])) return part->args[0];
    return sys__opcodes__zzprivate_name_string(part, held);
}

/* An int part's decimal digits, a minus before a negative one, into `digits`: their count. */
static __device__ inline uint64_t sys__opcodes__zzprivate_digits(int64_t value, uint8_t digits[24]) {
    uint8_t reversed[24];
    uint64_t n = 0ull;
    uint64_t magnitude = value < 0 ? (uint64_t)0 - (uint64_t)value : (uint64_t)value;
    do { reversed[n++] = (uint8_t)('0' + magnitude % 10ull); magnitude /= 10ull; } while (magnitude != 0ull);
    uint64_t at = 0ull;
    if (value < 0) digits[at++] = '-';
    while (n != 0ull) digits[at++] = reversed[--n];
    return at;
}

/* `(sys__string__concatenate a b …)` — a new string, the parts' texts one after another: a part a string, a quoted
 * name or an int (its decimal digits). ⚖ 2026-12-05 *"the function should be sys__string__concatenate and a sys__string__to_name if you really need it
 * to be a different data type"* — a generic's conversion named from two datatypes: `(sys__string__to_name
 * (sys__string__concatenate 'nn__matrix__convert_ (nn__matrix__datatype m) '_ 'tqfp16))`. Anything else refused (TYPE),
 * a text longer than SYS__OPCODES__CONCATENATE_BYTES_MAX too (OPCN). */
static __device__ sys__heap_node sys_abi__string__concatenate(const sys__heap_node* argv, unsigned argc,
                                                                        sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc < 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint8_t text[SYS__OPCODES__CONCATENATE_BYTES_MAX];
    uint64_t length = 0ull;
    for (unsigned i = 0u; i < argc; ++i) {
        if (argv[i].dtype == SYS__KIND__VALUE_INT) {           /* ⚖ 2026-12-23 a string joined with a number */
            uint8_t digits[24];
            const uint64_t part = sys__opcodes__zzprivate_digits((int64_t)argv[i].args[0], digits);
            if (part > SYS__OPCODES__CONCATENATE_BYTES_MAX - length) return sys__engine__abi__error(SYS__OPCODES__FAULT_TEXT_LENGTH);
            for (uint64_t j = 0ull; j < part; ++j) text[length + j] = digits[j];
            length += part;
            continue;
        }
        bool held = false;
        const uint64_t string = sys__opcodes__zzprivate_text_of(&argv[i], &held);
        if (string == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
        const uint64_t part = sys__string__length(string);
        const uint8_t* bytes = sys__string__bytes(string);
        const bool fits = bytes != 0 && part <= SYS__OPCODES__CONCATENATE_BYTES_MAX - length;
        for (uint64_t j = 0ull; fits && j < part; ++j) text[length + j] = bytes[j];
        if (held) (void)sys__heap_object__release(string);
        if (!fits) return sys__engine__abi__error(SYS__OPCODES__FAULT_TEXT_LENGTH);
        length += part;
    }
    const uint64_t made = sys__string__create(text, length);
    if (made == 0ull) return sys__heap_node__nothing();            /* the making already raised */
    return sys__heap_object__reference_to(made);                    /* the string's own hold, handed over */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__string__concatenate)

/* `(sys__string__to_name s)` — the name a string spells, as the composer writes that name where the verb runs: the same
 * value as the name a program writes. A name answers itself; anything else refused (TYPE). */
static __device__ sys__heap_node sys_abi__string__to_name(const sys__heap_node* argv, unsigned argc,
                                                                    sys__engine__ctx* ctx) {
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    /* A name given makes the name its text spells, the same value: the answer is always one this verb made. */
    bool held = false;
    const uint64_t string = sys__opcodes__zzprivate_text_of(&argv[0], &held);
    if (string == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node name;
    const bool made = sys__closure_bindings__quoted_name(ctx == 0 ? 0 : ctx->base, sys__string__bytes(string),
                                                 sys__string__length(string), &name);
    if (held) (void)sys__heap_object__release(string);
    if (!made) return sys__engine__abi__error(SYS__OPCODES__FAULT_TEXT_LENGTH);
    return name;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__string__to_name)

/* Two texts — a string's or a quoted name's — compared byte by byte: below 0, 0 or above 0 as the first sorts before,
 * with or after the second, or false where either is no text. */
static __device__ inline bool sys__opcodes__zzprivate_compare(const sys__heap_node* argv, int* order) {
    bool held_a = false, held_b = false;
    const uint64_t a = sys__opcodes__zzprivate_text_of(&argv[0], &held_a);
    const uint64_t b = sys__opcodes__zzprivate_text_of(&argv[1], &held_b);
    const bool texts = a != 0ull && b != 0ull;
    if (texts) {
        const uint64_t la = sys__string__length(a), lb = sys__string__length(b);
        const uint8_t* ba = sys__string__bytes(a);
        const uint8_t* bb = sys__string__bytes(b);
        const uint64_t n = la < lb ? la : lb;
        *order = 0;
        for (uint64_t i = 0ull; *order == 0 && i < n; ++i) *order = (int)ba[i] - (int)bb[i];
        if (*order == 0) *order = la < lb ? -1 : la > lb ? 1 : 0;
    }
    if (held_a) (void)sys__heap_object__release(a);
    if (held_b) (void)sys__heap_object__release(b);
    return texts;
}

/* `(sys__string__equal a b) -> truth` — #t where the two texts are the same bytes, a string or a quoted name each: a
 * record's name built from parts against the one a table holds. Anything else refused (TYPE). */
static __device__ sys__heap_node sys_abi__string__equal(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    int order = 0;
    if (!sys__opcodes__zzprivate_compare(argv, &order)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__opcodes__truth(order == 0);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__string__equal)

/* `(sys__string__less_than a b) -> truth` — #t where the first text sorts before the second, byte by byte, a shorter one
 * before a longer it begins: names put in order. Anything but two texts refused (TYPE). */
static __device__ sys__heap_node sys_abi__string__less_than(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    int order = 0;
    if (!sys__opcodes__zzprivate_compare(argv, &order)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__opcodes__truth(order < 0);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__string__less_than)

/* `(sys__string__begins_with text prefix) -> truth` — #t where the first text's bytes begin with the second's, a string or
 * a quoted name each: a model's type read from its config against a family's (`'qwen3_5` takes `qwen3_5_text` and
 * `qwen3_5_moe_text`). Anything but two texts refused (TYPE). */
static __device__ sys__heap_node sys_abi__string__begins_with(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    bool held_text = false, held_prefix = false;
    const uint64_t text = sys__opcodes__zzprivate_text_of(&argv[0], &held_text);
    const uint64_t prefix = sys__opcodes__zzprivate_text_of(&argv[1], &held_prefix);
    bool begins = false;
    if (text != 0ull && prefix != 0ull) {
        const uint64_t lt = sys__string__length(text), lp = sys__string__length(prefix);
        const uint8_t* bt = sys__string__bytes(text);
        const uint8_t* bp = sys__string__bytes(prefix);
        begins = lp <= lt;
        for (uint64_t i = 0ull; begins && i < lp; ++i) begins = bt[i] == bp[i];
    }
    const bool texts = text != 0ull && prefix != 0ull;
    if (held_text) (void)sys__heap_object__release(text);
    if (held_prefix) (void)sys__heap_object__release(prefix);
    if (!texts) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__opcodes__truth(begins);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__string__begins_with)

/* `(sys__string__ends_with text suffix) -> truth` — #t where the first text's bytes end with the second's, a string or a
 * quoted name each: a record's name against a kind of record (`'norm_weight` takes every norm's gain). Anything but two
 * texts refused (TYPE). */
static __device__ sys__heap_node sys_abi__string__ends_with(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    bool held_text = false, held_suffix = false;
    const uint64_t text = sys__opcodes__zzprivate_text_of(&argv[0], &held_text);
    const uint64_t suffix = sys__opcodes__zzprivate_text_of(&argv[1], &held_suffix);
    bool ends = false;
    if (text != 0ull && suffix != 0ull) {
        const uint64_t lt = sys__string__length(text), ls = sys__string__length(suffix);
        const uint8_t* bt = sys__string__bytes(text);
        const uint8_t* bs = sys__string__bytes(suffix);
        ends = ls <= lt;
        for (uint64_t i = 0ull; ends && i < ls; ++i) ends = bt[lt - ls + i] == bs[i];
    }
    const bool texts = text != 0ull && suffix != 0ull;
    if (held_text) (void)sys__heap_object__release(text);
    if (held_suffix) (void)sys__heap_object__release(suffix);
    if (!texts) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__opcodes__truth(ends);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__string__ends_with)

/* `(sys__string__to_verb s) -> any` — the verb or the binding the text names, to call with `sys__funcall`: a verb's name
 * where a package has a verb of it — a verb wins, as at the head of a form — else the value the name is bound to here, a
 * procedure a program defined or any other value. ⚖ 2026-12-23 *"you should be able to manipulate strings and to cast a
 * string to a verb"*: a loader builds an `ai_…__…` name from a model's records and calls it. A text that names neither
 * refused (STRV), anything but a text (TYPE), a text too long to be a name (OPCN). */
static __device__ sys__heap_node sys_abi__string__to_verb(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    bool held = false;
    const uint64_t string = sys__opcodes__zzprivate_text_of(&argv[0], &held);
    if (string == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node name;
    const bool made = sys__closure_bindings__quoted_name(ctx == 0 ? 0 : ctx->base, sys__string__bytes(string),
                                                         sys__string__length(string), &name);
    if (held) (void)sys__heap_object__release(string);
    if (!made) return sys__engine__abi__error(SYS__OPCODES__FAULT_TEXT_LENGTH);
    sys__heap_node verb;
    if (sys__opcodes__zzprivate_verb_cell(&name, &verb)) return name;
    if (ctx == 0) return sys__engine__abi__error(SYS__STRING__FAULT_NO_VERB);
    const uint64_t bindings = sys__closure_bindings__zzpackage_named(ctx->base, 0ull);
    if (!sys__closure_bindings__bound(bindings, &name)) return sys__engine__abi__error(SYS__STRING__FAULT_NO_VERB);
    return sys__closure_bindings__get(bindings, &name);               /* the binding's value, its hold handed over */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__string__to_verb)

/* `(sys__list__position list:list value:any) -> int` — where `value` first stands in `list`, counted from 0 as `nth`
 * counts, by `sys__eq`'s rule: the same kind and the same word, a name the list holds as written read as that name
 * quoted. A value the list does not hold is refused (OPCL). ⚖ 2026-12-06 *"the enum could be as simple as being a list
 * of values and nn__element_cache__type_value being (sys__list__position nn__element__cache__types 'type )"*. */
static __device__ sys__heap_node sys_abi__list__position(const sys__heap_node* argv, unsigned argc,
                                                                   sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__QUOTED_LIST || argv[0].args[0] == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t list = argv[0].args[0], length = sys__sublist__length(list);
    for (uint64_t i = 0ull; i < length; ++i) {
        sys__heap_node held = sys__sublist__nth(list, i);
        if (held.dtype == SYS__KIND__BINDING_REFERENCE)        held.dtype = SYS__KIND__QUOTED_NAME;
        if (held.dtype == SYS__KIND__STRING_BINDING_REFERENCE) held.dtype = SYS__KIND__QUOTED_STRING_NAME;
        if (held.dtype == argv[1].dtype && held.args[0] == argv[1].args[0]) {
            sys__heap_node position = sys__heap_node__nothing();
            position.dtype = SYS__KIND__VALUE_INT; position.num_args = 0u; position.op_code = 0ull;
            position.args[0] = i;
            return position;
        }
    }
    return sys__engine__abi__error(SYS__OPCODES__FAULT_NOT_LISTED);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__list__position)
#undef SYS__OPCODES__ZZPRIVATE_VERB_GATHER
#undef SYS__OPCODES__ZZPRIVATE_VERB_IS

/* ── A PROCEDURE, AND WHAT MAKES ONE ─────────────────────────────────────────────────────────────────
 * A procedure is a PICTURE of two things: the names its arguments are bound to, and the body to run —
 * plain arrays all the way down, which nothing writes once `defun` has made them. It is an ordinary object
 * of an ordinary kind, so it is held, released and put in a binding like any value — ⚖ and a `defun`'s
 * destination is LEXICAL, so what `defun` does is BIND A NAME. Nothing here has a table of functions; a
 * function is what a name means.
 * ⭐ A PICTURE BECAUSE EVERY CALL READS A PROCEDURE AND NONE WRITES IT. A call makes a list of its own out
 * of the body and runs that, and the picture is read without a hold — so a binding every worker shares
 * hands each of them a procedure it can copy with nothing to wait on.
 * ⛳ A PROCEDURE OF NO PARAMETERS HAS NIL WHERE THEIR NAMES WOULD BE, because an empty list is nil in a
 * picture.
 * ────────────────────────────────────────────────────────────────────────────────────────────────── */
/* ⛳ THE LAYOUT IS DESCRIBED IN `procedure.cuh`, WITH THE KIND — this file writes the two halves and
 * reads what they mean from where the thing itself is described. */

/* `(sys__defun env:env 'name:name 'parameters:form 'body:form) -> truth` — define a procedure of the parameters and the
 * body and bind it to the name in the specified environment — set where the environment holds the name, made where it
 * does not.
 * ⛳ THE PARAMETERS AND BODY ARRIVE QUOTED, for the reason every unevaluated thing here does — the scan
 * does not descend into a value, so a body is not run at the moment it is written down. */
static __device__ sys__heap_node sys_abi__defun(const sys__heap_node* argv, unsigned argc,
                                                            sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    /* ⛳ 0 FOR THE ENVIRONMENT IS THE ONE THIS COMPUTATION RUNS IN — ▶ `sys__closure_bindings__zzpackage_named` */
    const uint64_t       env    = sys__closure_bindings__zzpackage_named(ctx->base, argv[0].args[0]);
    const sys__heap_node name   = argv[1];
    const sys__heap_node params = argv[2];
    const sys__heap_node body   = argv[3];
    /* ⭐⭐ NIL IS ACCEPTED WHERE THE PARAMETERS GO, AND THAT IS WHAT A PROCEDURE OF NO PARAMETERS IS.
     * ⚖ nil IS the empty list, so the door agrees with what is already true inside: a picture turns an
     * empty list into nil, and refusing it here made the going-in disagree with the coming-out.
     * ⛳ THE BODY IS NOT GIVEN THE SAME LATITUDE — there is no reading of nil that is a thing to do. */
    bool params_ok = params.dtype == SYS__KIND__QUOTED_LIST
                  || params.dtype == SYS__KIND__VALUE_NULL;
    const uint64_t arity = params.dtype == SYS__KIND__QUOTED_LIST
                         ? sys__sublist__length(params.args[0]) : 0ull;
    for (uint64_t i = 0ull; params_ok && i < arity; ++i)
        params_ok = sys__closure_bindings__quoted(sys__sublist__nth(params.args[0], i).dtype);
    if (!params_ok || !sys__closure_bindings__quoted(name.dtype) || body.dtype != SYS__KIND__QUOTED_LIST)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);

    /* The procedure is the picture of `(params body)`: the pair is only the way there and goes at once. */
    const uint64_t pair = sys__list__create();
    if (pair == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    (void)sys__sublist__append(pair, &params);
    (void)sys__sublist__append(pair, &body);
    const uint64_t proc = sys__sublist__deep_copy_to_node_array(pair);
    (void)sys__heap_object__release(pair);
    if (proc == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);

    /* ⭐ TAGGED, NOT SHAPED. */
    sys__procedure__zzpackage_adopt(proc);
    sys__heap_node value = sys__heap_object__reference_to(proc);
    value.dtype = SYS__KIND__PROCEDURE_REFERENCE;
    const bool ok = sys__closure_bindings__define(env, &name, &value);
    (void)sys__heap_object__release(proc);            /* the binding holds it now */
    return sys__opcodes__truth(ok);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__defun)

#endif /* SILVANN__PACKAGES_SYS_CPU_OPCODES_OPCODES_ABI_CUH */
