#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_PRODUCTS__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_PRODUCTS__ABI_CUH
/* ══ A LIST OF PRODUCTS, BOUND WHEN THE PROGRAM LOADS (src/docs/design/nn_six_products_contracts.md §2b) ════════════════
 * A program's init lowers a site's list — `(fastGEMV ((x Wq q) (x Wk k) (x Wv v)))` — once into a list here: `new` names
 * the contract, `add` an entry (its input, its matrix, its out), `step` a final step of the entry added last. A token's
 * step is then `run`: one door, the family's launches, whatever the list holds. A token changes the data in the buffers,
 * never the list, so the list keeps its operands' addresses; the program keeps the buffers it names for as long as it runs
 * the list. A list is its worker's: the first `add` binds it to that worker's doors. */
#include <stdlib.h>                                 /* a typed list's table in RAM: calloc, free */
#include <string.h>                                 /* a RAM pointer read back from a list's word: memcpy */
#include "../doors.cuh"
#include "vector__abi.cuh"

typedef struct nn__products__held {
    nn__products list;
    const nn__dispatcher* nn;           /* the worker's doors the list was made for */
    uint64_t contract;
    uint64_t entries;                   /* the node array `nn__products__of` made it from, held, or 0 */
} nn__products__held;

static nn__products__held nn__products__zzprivate_lists[NN__PRODUCTS__LISTS_MAX];
static uint64_t nn__products__zzprivate_made = 0ull;

/* An integer as a value. */
static inline sys__heap_node nn__products__zzprivate_integer(uint64_t v) {
    sys__heap_node cell = sys__heap_node__nothing();
    cell.dtype = SYS__KIND__VALUE_INT; cell.num_args = 0u; cell.op_code = 0ull;
    cell.args[0] = v;
    return cell;
}

/* The list an operand names, or 0. */
static inline nn__products__held* nn__products__zzprivate_list(const sys__heap_node* operand) {
    if (operand->dtype != SYS__KIND__VALUE_INT || operand->args[0] >= nn__products__zzprivate_made) return 0;
    return &nn__products__zzprivate_lists[operand->args[0]];
}

/* `(nn__products__new contract)` — an empty list of products under `contract` (`nn__products__exact`, nn's order), to be
 * filled by `nn__products__add` and `nn__products__step` and run by `nn__products__run`. Answers the list, an integer.
 * Refused: another contract (NMDT), more lists than the engine keeps (NPLI). */
static sys__heap_node nn_abi__products__new(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[0].args[0] != NN__PRODUCTS__CONTRACT_EXACT) return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    if (nn__products__zzprivate_made >= NN__PRODUCTS__LISTS_MAX) return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
    const uint64_t at = nn__products__zzprivate_made++;
    nn__products__zzprivate_lists[at].contract = argv[0].args[0];   /* a list's place is never reused: it starts empty */
    return nn__products__zzprivate_integer(at);
}

/* An entry put on the list: `matrix` times `x` into `out`, read and checked. 0, or the refusal. */
static inline uint64_t nn__products__zzprivate_add(nn__products__held* held, const nn__dispatcher* nn, const sys__heap_node* x,
                                                   const sys__heap_node* matrix_ref, const sys__heap_node* out) {
    if (held->list.count >= NN__PRODUCTS__MAX || (held->nn != 0 && held->nn != nn)) return NN__PRODUCTS__FAULT_LIST;
    nn__matrix__read_out matrix;
    uint64_t fault_reason = nn__matrix__read(matrix_ref, &matrix);
    if (fault_reason == 0ull && (matrix.vector || !NN__DATATYPE_IS_TURBOQUANT(matrix.datatype))) fault_reason = NN__MATRIX__FAULT_DATATYPE;
    uint64_t x_at = 0ull, x_type = 0ull, x_length = 0ull, out_at = 0ull, out_type = 0ull, out_length = 0ull;
    if (fault_reason == 0ull) fault_reason = nn__vector__zzpackage_operand(x, &x_at, &x_type, &x_length);
    if (fault_reason == 0ull) fault_reason = nn__vector__zzpackage_operand(out, &out_at, &out_type, &out_length);
    if (fault_reason == 0ull && (x_type != NN__DATATYPE_FP16 || out_type != NN__DATATYPE_FP16)) fault_reason = NN__PRIMITIVES__FAULT_DATATYPE;
    if (fault_reason == 0ull && (x_length != matrix.cols || out_length != matrix.rows)) fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    const uint64_t bits = fault_reason == 0ull ? NN__DATATYPE_TURBOQUANT_BITS(matrix.datatype) : 0ull;
    if (fault_reason == 0ull && (matrix.rows > matrix.data_room / nn__turboquant__row_bytes(bits, matrix.cols) || matrix.rows > matrix.lut_room / 2ull))
        fault_reason = NN__PRIMITIVES__FAULT_BOUNDS;
    if (fault_reason != 0ull) return fault_reason;
    const uint64_t k = held->list.count++;
    held->nn = nn;
    held->list.codes[k] = matrix.data_at; held->list.luts[k] = matrix.lut_at; held->list.rows[k] = matrix.rows;
    held->list.columns[k] = matrix.cols; held->list.d[k] = bits; held->list.x[k] = x_at; held->list.out[k] = out_at;
    return 0ull;
}

/* A step put after the last entry's steps: `kind`, its operand read where the kind reads one. 0, or the refusal. */
static inline uint64_t nn__products__zzprivate_step(nn__products__held* held, uint64_t kind, const sys__heap_node* operand) {
    if (held->list.count == 0ull) return NN__PRODUCTS__FAULT_LIST;
    if (kind == NN__PRODUCTS__STEP_END || kind > NN__PRODUCTS__STEP_LAST) return NN__MATRIX__FAULT_DATATYPE;
    const uint64_t e = held->list.count - 1ull;
    uint64_t at = 0ull;
    if (kind == NN__PRODUCTS__STEP_BIAS || kind == NN__PRODUCTS__STEP_SCALE_FEATURE || kind == NN__PRODUCTS__STEP_SCALE_POSITION) {
        uint64_t type = 0ull, length = 0ull;
        const uint64_t fault_reason = nn__vector__zzpackage_operand(operand, &at, &type, &length);
        if (fault_reason != 0ull) return fault_reason;
        if (type != NN__DATATYPE_FP16) return NN__PRIMITIVES__FAULT_DATATYPE;
        if (length < (kind == NN__PRODUCTS__STEP_SCALE_POSITION ? 1ull : held->list.rows[e])) return NN__PRIMITIVES__FAULT_BOUNDS;
    }
    uint64_t s = 0ull;
    while (s < NN__PRODUCTS__STEPS && held->list.step[e * NN__PRODUCTS__STEPS + s] != NN__PRODUCTS__STEP_END) ++s;
    if (s == NN__PRODUCTS__STEPS) return NN__PRODUCTS__FAULT_LIST;
    held->list.step[e * NN__PRODUCTS__STEPS + s] = kind;
    held->list.operand[e * NN__PRODUCTS__STEPS + s] = at;
    return 0ull;
}

/* `(nn__products__add list x matrix out)` — an entry: `matrix`, a TurboQuant matrix, times `x`, halves of its columns,
 * into `out`, halves of its rows. Answers the list. Refused: no such list, a full one or another worker's (NPLI), a
 * matrix that is not TurboQuant (NMDT), vectors of other lengths (NPLN) or other datatypes (NPDT). */
static sys__heap_node nn_abi__products__add(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__products__held* held = nn__products__zzprivate_list(&argv[0]);
    if (held == 0) return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t fault_reason = nn__products__zzprivate_add(held, nn, &argv[1], &argv[2], &argv[3]);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(nn__products__step list kind operand)` — a final step of the entry added last, after its steps so far: `kind` one of
 * `nn__products__step__round`, `__bias`, `__scale_feature`, `__scale_position`, `__softplus`, `__sigmoid`; `operand` a
 * vector of halves — a feature's for `bias` and `scale_feature` (the entry's rows at the least), one element for
 * `scale_position` — or 0 where the step reads none. Answers the list. Refused: no entry or no room for another step
 * (NPLI), an unknown kind (NMDT), an operand too short (NPBN) or not halves (NPDT). */
static sys__heap_node nn_abi__products__step(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    nn__products__held* held = nn__products__zzprivate_list(&argv[0]);
    if (held == 0) return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
    if (argv[1].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t fault_reason = nn__products__zzprivate_step(held, argv[1].args[0], &argv[2]);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return nn_abi__answer__operand(&argv[0]);
}

/* A node array an operand names, and its length; 0 where it names none. */
static inline uint64_t nn__products__zzprivate_array(const sys__heap_node* operand, uint64_t* length) {
    if (!sys__heap_node__carries_reference(operand->dtype) || !sys__node_array__is(operand->args[0])) return 0ull;
    *length = sys__node_array__length(operand->args[0]);
    return operand->args[0];
}

/* ══ ⭐⭐ THE TYPED LIST — `nn__products__of` (src/docs/design/nn_six_products_contracts.md §2, §2b, §4; ⚖ 2026-12-21 §NN-314) ══
 * A program's entries are nn's objects held in node arrays; binding reads each into an `nn__operand` and writes the table
 * once, on the worker and in RAM (`nn__products_table`, ▶ `contracts/abi/gpu.cuh`). The list is an object: released, it gives
 * back the table, the family's plan and its hold on the entries. */
static uint64_t nn__products__zzprivate_live = 0ull;                 /* the typed lists alive, held to NN__PRODUCTS__LISTS_MAX */

static __device__ SYS__NOINLINE void nn__matrix_view__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack) {
    if (head == 0) return;
    const uint64_t parent = head[1].args[NN__MATRIX_VIEW__PARENT];
    head[1].args[NN__MATRIX_VIEW__PARENT] = 0ull;   /* ⛳ cleared first: a hook must not hand the same hold twice */
    if (parent != 0ull) { sys__heap_node reference = sys__heap_object__reference_to(parent); sys__stack__transfer(releaser_stack, &reference); }
}

/* `(nn__matrix__view matrix row_start rows column_start columns)` — rows `row_start …` and columns `column_start …` of a matrix,
 * `rows` by `columns`, as a list of products reads them: the matrix's base, stride and height, and these (nothing copied).
 * A TurboQuant matrix's column view starts on a rotation block (a multiple of 32). Answers the view, which holds the
 * matrix. Refused: no matrix (NMNO), a block past it or an empty one (NPBN), a TurboQuant column start off a block (NMSH). */
static sys__heap_node nn_abi__matrix__view(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    for (unsigned i = 1u; i < 5u; ++i)
        if (argv[i].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    nn__matrix__read_out m;
    const uint64_t fault_reason = nn__matrix__read(&argv[0], &m);
    if (fault_reason != 0ull || argv[0].dtype != SYS__KIND__OBJECT_REFERENCE) return sys__engine__abi__error(fault_reason != 0ull ? fault_reason : SYS__OPCODES__FAULT_TYPE);
    const uint64_t row_start = argv[1].args[0], rows = argv[2].args[0], column_start = argv[3].args[0], columns = argv[4].args[0];
    if (rows == 0ull || columns == 0ull || row_start > m.rows || rows > m.rows - row_start || column_start > m.cols || columns > m.cols - column_start)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    if (NN__DATATYPE_IS_TURBOQUANT(m.datatype) && column_start % 32ull != 0ull) return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    sys__heap_node* made = sys__heap__make(NN__KIND__MATRIX_VIEW);
    if (made == 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    made[1] = sys__heap_node__nothing();
    made[1].dtype = SYS__KIND__VALUE_INT; made[1].num_args = 0u; made[1].op_code = 0ull;
    (void)sys__heap_object__retain(argv[0].args[0]);                          /* the view's hold on its matrix */
    made[1].args[NN__MATRIX_VIEW__PARENT] = argv[0].args[0];
    made[1].args[NN__MATRIX_VIEW__ROW_START] = row_start;
    made[1].args[NN__MATRIX_VIEW__ROWS] = rows;
    made[1].args[NN__MATRIX_VIEW__COLUMN_START] = column_start;
    made[1].args[NN__MATRIX_VIEW__COLUMNS] = columns;
    return sys__heap_object__reference_to(sys__heap__offset(made + 1));
}

/* An operand read: a matrix, a matrix's view, a TurboQuant or tqint8 vector, or a typed vector or view. Its room (`*room`,
 * bytes from `at`) and its scales' (`*scales_room`). 0, or the refusal. */
static inline uint64_t nn__products__zzprivate_operand(const sys__heap_node* ref, nn__operand* o, uint64_t* room, uint64_t* scales_room) {
    if (ref->dtype == SYS__KIND__OBJECT_REFERENCE && ref->args[0] != 0ull) {
        const sys__heap_node* view = sys__heap__object_full_address(ref->args[0]);
        if (view != 0 && sys__heap_object__is_type(view, NN__KIND__MATRIX_VIEW)) {
            const sys__heap_node parent = sys__heap_object__reference_to(view->args[NN__MATRIX_VIEW__PARENT]);
            const uint64_t fault_reason = nn__products__zzprivate_operand(&parent, o, room, scales_room);
            if (fault_reason != 0ull) return fault_reason;
            o->row_start = view->args[NN__MATRIX_VIEW__ROW_START]; o->rows = view->args[NN__MATRIX_VIEW__ROWS];
            o->column_start = view->args[NN__MATRIX_VIEW__COLUMN_START]; o->columns = view->args[NN__MATRIX_VIEW__COLUMNS];
            *room = (o->row_start + o->rows) * o->stride;          /* the view's rows from the parent's base, for `holds` */
            return 0ull;
        }
    }
    nn__matrix__read_out m;
    if (nn__matrix__read(ref, &m) == 0ull) {
        o->at = m.data_at; o->scales = m.lut_at; o->format = m.datatype;
        o->rows = m.rows; o->height = m.rows; o->columns = m.cols;
        o->stride = nn__matrix__row_bytes(m.datatype, m.cols);
        o->row_start = 0ull; o->column_start = 0ull; o->scales_stride = 0ull;
        *room = m.data_room; *scales_room = m.lut_room;
        return o->stride == 0ull ? NN__MATRIX__FAULT_DATATYPE : 0ull;
    }
    uint64_t at = 0ull, type = 0ull, length = 0ull;
    const uint64_t fault_reason = nn__vector__zzpackage_operand(ref, &at, &type, &length);
    if (fault_reason != 0ull) return fault_reason;
    if (type != NN__DATATYPE_FP16 && type != NN__DATATYPE_TQFP16 && type != NN__DATATYPE_FP32) return NN__PRIMITIVES__FAULT_DATATYPE;
    o->at = at; o->scales = 0ull; o->format = type; o->rows = 1ull; o->height = 1ull; o->columns = length;
    o->stride = length * NN__DATATYPE_WIDTH(type); o->row_start = 0ull; o->column_start = 0ull; o->scales_stride = 0ull;
    *room = o->stride; *scales_room = 0ull;
    return 0ull;
}

/* An operand's elements fit its rooms: its rows' bytes, and its scales' (2 bytes a TurboQuant row, 4 a tqint8 one). */
static inline bool nn__products__zzprivate_holds(const nn__operand* o, uint64_t room, uint64_t scales_room) {
    if (o->rows == 0ull || o->columns == 0ull || o->rows > room / o->stride) return false;
    if (o->format == NN__DATATYPE_TQINT8) return o->scales != 0ull && o->rows <= scales_room / 4ull;
    if (NN__DATATYPE_IS_TURBOQUANT(o->format)) return o->scales != 0ull && o->rows <= scales_room / 2ull;
    return true;
}

/* An entry read and checked under `contract` (`routed`: `a` and `out` rows of a group's products, ▶ `nn__products__of`): `a` a vector of `b`'s columns — halves (tqfp16 too), or under int8 tqint8 —
 * `b` a matrix — tq4, tq8 or halves; under int8 tq4, tq8 or tqint8 — and `out` a vector of `b`'s rows: halves, floats, or
 * quantised (tqint8, tq4, tq8). 0, or the refusal: another datatype (NMDT), other lengths (NPLN), a plane too small (NMPL). */
static inline uint64_t nn__products__zzprivate_entry(uint64_t contract, const sys__heap_node* a, const sys__heap_node* b, const sys__heap_node* out,
                                                     bool routed, nn__products_entry* e, uint64_t* cache) {
    uint64_t room = 0ull, scales_room = 0ull, fault_reason = 0ull;
    e->contract = contract;
    e->live = 0ull;
    /* ⭐ a head's view of a KV cache: its rows the cache's capacity, read up to the length it holds (block 4) */
    *cache = 0ull;
    const bool cached = nn__kv_cache__zzpackage_operand(b, &e->b, &e->live, cache) == 0ull;
    if (cached && routed) return NN__PRODUCTS__FAULT_LIST;
    if (!cached) {
        fault_reason = nn__products__zzprivate_operand(b, &e->b, &room, &scales_room);
        if (fault_reason != 0ull) return fault_reason;
    }
    const uint64_t bf = e->b.format;
    const bool int8 = contract == NN__PRODUCTS__CONTRACT_FAST_INT8;
    if (int8 ? (bf != NN__DATATYPE_TQ4 && bf != NN__DATATYPE_TQ8 && bf != NN__DATATYPE_TQINT8)
             : (bf != NN__DATATYPE_TQ4 && bf != NN__DATATYPE_TQ8 && bf != NN__DATATYPE_FP16 && bf != NN__DATATYPE_TQFP16))
        return NN__MATRIX__FAULT_DATATYPE;
    if (!cached && !nn__products__zzprivate_holds(&e->b, room, scales_room)) return NN__MATRIX__FAULT_PLANE;
    fault_reason = nn__products__zzprivate_operand(a, &e->a, &room, &scales_room);
    if (fault_reason != 0ull) return fault_reason;
    const uint64_t af = e->a.format;
    if (af != NN__DATATYPE_FP16 && af != NN__DATATYPE_TQFP16 && !(int8 && af == NN__DATATYPE_TQINT8)) return NN__PRIMITIVES__FAULT_DATATYPE;
    if (!nn__products__zzprivate_holds(&e->a, room, scales_room)) return NN__MATRIX__FAULT_PLANE;
    fault_reason = nn__products__zzprivate_operand(out, &e->out, &room, &scales_room);
    if (fault_reason != 0ull) return fault_reason;
    const uint64_t of = e->out.format;
    if (of != NN__DATATYPE_FP16 && of != NN__DATATYPE_TQFP16 && of != NN__DATATYPE_FP32 && of != NN__DATATYPE_TQINT8
        && of != NN__DATATYPE_TQ4 && of != NN__DATATYPE_TQ8) return NN__PRIMITIVES__FAULT_DATATYPE;
    if (!nn__products__zzprivate_holds(&e->out, room, scales_room)) return NN__MATRIX__FAULT_PLANE;
    if (!routed && (e->a.rows == 0ull || e->out.rows != e->a.rows)) return NN__PRIMITIVES__FAULT_LENGTH;
    /* the plain shape, or — read again once its modes are, ▶ `nn__products__of` — the transposed one */
    if ((e->a.columns != e->b.columns || e->out.columns != e->b.rows) && (routed || e->a.columns != e->b.rows || e->out.columns != e->b.columns))
        return NN__PRIMITIVES__FAULT_LENGTH;
    return 0ull;
}

/* A step read for entry `e`: its kind, and its parameter — a vector of halves long enough for the kind, a number's fp32 bits,
 * or 0 where the kind reads none. 0, or the refusal: an unknown kind or one the out's format cannot take (NMDT), an operand
 * too short (NPBN) or not halves (NPDT), a constant that is no number (NPLI). */
static inline uint64_t nn__products__zzprivate_typed_step(const nn__products_entry* e, const sys__heap_node* kind_ref, const sys__heap_node* operand,
                                                          nn__products_step* step) {
    if (kind_ref->dtype != SYS__KIND__VALUE_INT) return NN__PRODUCTS__FAULT_LIST;
    const uint64_t kind = kind_ref->args[0];
    if (kind == NN__PRODUCTS__STEP_END || kind >= NN__PRODUCTS__STEP_KINDS) return NN__MATRIX__FAULT_DATATYPE;
    const bool quantised = e->out.format == NN__DATATYPE_TQINT8 || NN__DATATYPE_IS_TURBOQUANT(e->out.format);
    if (quantised && (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY)) return NN__MATRIX__FAULT_DATATYPE;
    step->kind = kind;
    step->parameter = 0ull;
    if (kind == NN__PRODUCTS__STEP_SOFTMAX_PARTIAL) {
        /* ⭐ the softmax's first half (block 1): its state a residual's rows of floats, one an out row; `out` halves for P */
        /* the state: a vector of floats, or a float matrix's rows (or a view of them) whole, a residual's row each */
        if (e->out.format != NN__DATATYPE_FP16 && e->out.format != NN__DATATYPE_TQFP16) return NN__MATRIX__FAULT_DATATYPE;
        nn__operand state;
        uint64_t room = 0ull, scales_room = 0ull;
        const uint64_t fault_reason = nn__products__zzprivate_operand(operand, &state, &room, &scales_room);
        if (fault_reason != 0ull) return fault_reason;
        if (state.format != NN__DATATYPE_FP32 || state.column_start != 0ull) return NN__PRIMITIVES__FAULT_DATATYPE;
        const uint64_t w = NN__ATTENTION__RESIDUAL_FLOATS(e->b.columns);
        const bool fits = state.rows == 1ull ? state.columns >= e->out.rows * w
                                             : state.columns == w && state.stride == 4ull * w && state.rows >= e->out.rows;
        if (!fits) return NN__PRIMITIVES__FAULT_BOUNDS;
        step->parameter = state.at + state.row_start * state.stride;
        return 0ull;
    }
    if (kind == NN__PRODUCTS__STEP_SCALE || kind == NN__PRODUCTS__STEP_SOFTCAP) {
        float c = 0.0f;
        if (operand->dtype == SYS__KIND__VALUE_FLOAT) c = (float)sys__heap_node__real(operand->args[0]);
        else if (operand->dtype == SYS__KIND__VALUE_INT) c = (float)(int64_t)operand->args[0];
        else return NN__PRODUCTS__FAULT_LIST;
        union { float f; uint32_t u; } cast; cast.f = c;
        step->parameter = (uint64_t)cast.u;
        return 0ull;
    }
    uint64_t least = 0ull;
    if (kind == NN__PRODUCTS__STEP_BIAS || kind == NN__PRODUCTS__STEP_SCALE_FEATURE) least = e->out.columns;
    else if (kind == NN__PRODUCTS__STEP_SCALE_POSITION || kind == NN__PRODUCTS__STEP_DECAY) least = e->a.rows;
    else if (kind == NN__PRODUCTS__STEP_GATE_SIGMOID || kind == NN__PRODUCTS__STEP_GATE_SILU || kind == NN__PRODUCTS__STEP_GATE)
        least = e->out.rows * e->out.columns;
    if (least == 0ull) return 0ull;
    uint64_t at = 0ull, type = 0ull, length = 0ull;
    const uint64_t fault_reason = nn__vector__zzpackage_operand(operand, &at, &type, &length);
    if (fault_reason != 0ull) return fault_reason;
    if (type != NN__DATATYPE_FP16 && type != NN__DATATYPE_TQFP16) return NN__PRIMITIVES__FAULT_DATATYPE;
    if (length < least) return NN__PRIMITIVES__FAULT_BOUNDS;
    step->parameter = at;
    return 0ull;
}

/* Whether an entry's step list holds `kind`. */
static inline bool nn__products__zzprivate_has(const nn__products_step* steps, const nn__products_entry* e, uint64_t kind) {
    for (uint64_t k = 0ull; k < e->steps; ++k) if (steps[e->steps_at + k].kind == kind) return true;
    return false;
}

/* A RAM pointer a list's word keeps (its table, its doors): the process's own memory, never a card's. */
static inline void* nn__products__zzprivate_ram(uint64_t word) {
    void* at = 0;
    memcpy(&at, &word, sizeof at);
    return at;
}

static __device__ SYS__NOINLINE void nn__products__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack) {
    if (head == 0) return;
    nn__products_table* table = (nn__products_table*)nn__products__zzprivate_ram(head[1].args[NN__PRODUCTS__TABLE]);
    const uint64_t card = head[1].args[NN__PRODUCTS__CARD], entries = head[1].args[NN__PRODUCTS__ENTRIES];
    const sys__silicon_family__id family = (sys__silicon_family__id)head[1].args[NN__PRODUCTS__FAMILY];
    head[1].args[NN__PRODUCTS__TABLE] = 0ull;   /* ⛳ cleared first: a hook must not hand the same hold twice */
    head[1].args[NN__PRODUCTS__CARD] = 0ull;
    head[1].args[NN__PRODUCTS__ENTRIES] = 0ull;
    if (card != 0ull || (table != 0 && table->plan_at != 0ull)) (void)sys__device__completed(family);   /* no launch still reads them */
    if (table != 0 && table->plan_at != 0ull) sys__memory__free(family, (void*)(uintptr_t)table->plan_at);
    if (card != 0ull) sys__memory__free(family, (void*)(uintptr_t)card);
    if (table != 0) { free(table); if (nn__products__zzprivate_live != 0ull) --nn__products__zzprivate_live; }
    if (entries != 0ull) { sys__heap_node reference = sys__heap_object__reference_to(entries); sys__stack__transfer(releaser_stack, &reference); }
}

/* A KV cache an entry reads the length of (its heap offset), kept once among the list's `*count`. */
static inline void nn__products__zzprivate_remember(uint64_t* caches, uint64_t* count, uint64_t cache) {
    if (cache == 0ull) return;
    for (uint64_t c = 0ull; c < *count; ++c) if (caches[c] == cache) return;
    caches[(*count)++] = cache;
}

/* The bytes `n` rounds up to on 16. */
static inline uint64_t nn__products__zzprivate_on16(uint64_t n) { return (n + 15ull) & ~15ull; }

/* `(nn__products__of contract entries)` — a list of products under `contract` — `nn__products__exact`, `nn__products__fastfloat`
 * or `nn__products__fastint8` — made once from `entries`: a node array (`sys__node_array__of`) of entries, each a node array
 * `(a b out)`, `(a b out steps)` or `(a group out steps pairs)`: `b` a matrix times `a`, a vector of its columns, into `out`,
 * a vector of its rows — nn's objects (a matrix, a vector, a view), their formats read from them (▶
 * `nn__products__zzprivate_entry`) — and `steps` a node array of the entry's final steps in order (or 0 for none), each a
 * step's number (`nn__products__step__round` …) or a node array `(number parameter)`: a vector of halves, or a number for
 * `scale` and `softcap`. A routed entry's `group` is a node array of matrices of one format and shape, `a` and `out` matrices
 * of their rows, and `pairs` a buffer the router writes on the worker (▶ `nn__products_entry`). Answers the list, an `nn__products` object run by
 * `nn__products__run`; it holds `entries`, so the buffers they name live as long as the list, and its table on the worker
 * is given back when it is released. Refused: another contract (NMDT); an entry or a step of another shape, two entries
 * writing one out but by `accumulate`, or more lists alive than NN__PRODUCTS__LISTS_MAX (NPLI); as an entry's or a step's
 * reading refuses; the worker's memory short (NPND). */
static sys__heap_node nn_abi__products__of(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t contract = argv[0].args[0];
    if (contract != NN__PRODUCTS__CONTRACT_EXACT && contract != NN__PRODUCTS__CONTRACT_FAST_FLOAT && contract != NN__PRODUCTS__CONTRACT_FAST_INT8)
        return sys__engine__abi__error(NN__MATRIX__FAULT_DATATYPE);
    uint64_t count = 0ull;
    const uint64_t entries = nn__products__zzprivate_array(&argv[1], &count);
    if (entries == 0ull || count == 0ull) return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (nn__products__zzprivate_live >= NN__PRODUCTS__LISTS_MAX) return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
    /* the steps counted first, so the RAM table is one block: the table, its entries, its steps */
    uint64_t step_count = 0ull, matrix_count = 0ull;
    for (uint64_t e = 0ull; e < count; ++e) {
        const sys__heap_node entry = sys__node_array__borrow(entries, e);
        uint64_t parts = 0ull;
        const uint64_t at = nn__products__zzprivate_array(&entry, &parts);
        if (at == 0ull || parts < 3ull || parts > 5ull) return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
        const sys__heap_node b_ref = sys__node_array__borrow(at, 1ull);
        uint64_t group = 0ull;
        if (nn__products__zzprivate_array(&b_ref, &group) != 0ull) {
            if (group == 0ull || parts != 5ull) return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
            matrix_count += group;
        }
        if (parts == 3ull) continue;
        const sys__heap_node steps_ref = sys__node_array__borrow(at, 3ull);
        uint64_t n = 0ull;
        if (nn__products__zzprivate_array(&steps_ref, &n) == 0ull && !(steps_ref.dtype == SYS__KIND__VALUE_INT && steps_ref.args[0] == 0ull))
            return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
        step_count += n;
    }
    const uint64_t entries_bytes = nn__products__zzprivate_on16(count * sizeof(nn__products_entry));
    const uint64_t steps_bytes = nn__products__zzprivate_on16((step_count == 0ull ? 1ull : step_count) * sizeof(nn__products_step));
    const uint64_t matrices_bytes = nn__products__zzprivate_on16((matrix_count == 0ull ? 1ull : matrix_count) * sizeof(nn__operand));
    const uint64_t caches_bytes = nn__products__zzprivate_on16(2ull * count * sizeof(uint64_t));   /* two caches an entry at most */
    uint8_t* ram = (uint8_t*)calloc(1u, (size_t)(nn__products__zzprivate_on16(sizeof(nn__products_table)) + entries_bytes + steps_bytes + matrices_bytes
                                                 + caches_bytes));
    if (ram == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn__products_table* table = (nn__products_table*)ram;
    nn__products_entry* made = (nn__products_entry*)(ram + nn__products__zzprivate_on16(sizeof(nn__products_table)));
    nn__products_step* steps = (nn__products_step*)((uint8_t*)made + entries_bytes);
    nn__operand* matrices = (nn__operand*)((uint8_t*)steps + steps_bytes);
    uint64_t* caches = (uint64_t*)((uint8_t*)matrices + matrices_bytes);
    uint64_t cache_count = 0ull;
    uint64_t fault_reason = 0ull, steps_at = 0ull, scratch_bytes = 0ull, matrices_at = 0ull;
    for (uint64_t e = 0ull; e < count && fault_reason == 0ull; ++e) {
        const sys__heap_node entry = sys__node_array__borrow(entries, e);
        uint64_t parts = 0ull;
        const uint64_t at = nn__products__zzprivate_array(&entry, &parts);
        const sys__heap_node a = sys__node_array__borrow(at, 0ull), out = sys__node_array__borrow(at, 2ull);
        sys__heap_node b = sys__node_array__borrow(at, 1ull);
        uint64_t group = 0ull;
        const uint64_t group_array = nn__products__zzprivate_array(&b, &group);
        if (group_array != 0ull) b = sys__node_array__borrow(group_array, 0ull);   /* a group: its first matrix the shape */
        uint64_t cache = 0ull;
        fault_reason = nn__products__zzprivate_entry(contract, &a, &b, &out, group_array != 0ull, &made[e], &cache);
        if (fault_reason == 0ull) nn__products__zzprivate_remember(caches, &cache_count, cache);
        made[e].steps_at = steps_at;
        made[e].steps = 0ull;
        if (fault_reason == 0ull && group_array != 0ull) {
            /* ⭐ a routed entry: every matrix of the group of the first's format and shape, and the pairs buffer the router writes */
            made[e].group_at = matrices_at;
            made[e].group = group;
            for (uint64_t g = 0ull; g < group && fault_reason == 0ull; ++g) {
                const sys__heap_node member = sys__node_array__borrow(group_array, g);
                uint64_t room = 0ull, scales_room = 0ull;
                nn__operand* m = &matrices[matrices_at + g];
                fault_reason = nn__products__zzprivate_operand(&member, m, &room, &scales_room);
                if (fault_reason == 0ull && (m->format != made[e].b.format || m->rows != made[e].b.rows || m->columns != made[e].b.columns))
                    fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
                if (fault_reason == 0ull && !nn__products__zzprivate_holds(m, room, scales_room)) fault_reason = NN__MATRIX__FAULT_PLANE;
            }
            matrices_at += group;
            const sys__heap_node pairs_ref = sys__node_array__borrow(at, 4ull);
            uint64_t pairs_at = 0ull, pairs_room = 0ull;
            if (fault_reason == 0ull && (!nn__primitives__room(&pairs_ref, &pairs_at, &pairs_room) || pairs_room < 4ull || pairs_at % 4ull != 0ull))
                fault_reason = SYS__OPCODES__FAULT_TYPE;
            made[e].pairs = pairs_at;
        }
        if (fault_reason == 0ull && parts >= 4ull) {
            const sys__heap_node steps_ref = sys__node_array__borrow(at, 3ull);
            uint64_t n = 0ull;
            const uint64_t list = nn__products__zzprivate_array(&steps_ref, &n);
            for (uint64_t k = 0ull; k < n && fault_reason == 0ull; ++k) {
                const sys__heap_node step = sys__node_array__borrow(list, k);
                sys__heap_node kind = step, operand = sys__heap_node__nothing();
                uint64_t pair_count = 0ull;
                const uint64_t pair = nn__products__zzprivate_array(&step, &pair_count);
                if (pair != 0ull) {
                    if (pair_count != 2ull && pair_count != 3ull) { fault_reason = NN__PRODUCTS__FAULT_LIST; break; }
                    kind = sys__node_array__borrow(pair, 0ull);
                    operand = sys__node_array__borrow(pair, 1ull);
                }
                /* ⭐ the causal mode (block 3): `(nn__products__mode__causal cache group)` — the entry's, not a step */
                if (kind.dtype == SYS__KIND__VALUE_INT && kind.args[0] == NN__PRODUCTS__MODE_CAUSAL) {
                    const sys__heap_node group = pair_count == 3ull ? sys__node_array__borrow(pair, 2ull) : sys__heap_node__nothing();
                    const sys__heap_node* cache = nn__kv_cache__zzpackage_of(&operand);
                    if (cache == 0 || group.dtype != SYS__KIND__VALUE_INT || group.args[0] == 0ull || made[e].a.rows % group.args[0] != 0ull
                        || made[e].pairs != 0ull || made[e].causal_group != 0ull) { fault_reason = NN__PRODUCTS__FAULT_LIST; break; }
                    made[e].causal_at = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__LENGTH_AT);
                    made[e].causal_group = group.args[0];
                    nn__products__zzprivate_remember(caches, &cache_count, operand.args[0]);
                    continue;
                }
                /* ⭐ the transposed mode (block 2): `nn__products__mode__transposed`, or `(… 0)` */
                if (kind.dtype == SYS__KIND__VALUE_INT && kind.args[0] == NN__PRODUCTS__MODE_TRANSPOSED) {
                    if (pair_count == 3ull || made[e].pairs != 0ull || contract == NN__PRODUCTS__CONTRACT_FAST_INT8
                        || made[e].a.columns != made[e].b.rows || made[e].out.columns != made[e].b.columns)
                        { fault_reason = NN__PRODUCTS__FAULT_LIST; break; }
                    made[e].transposed = 1ull;
                    continue;
                }
                if (pair_count == 3ull) { fault_reason = NN__PRODUCTS__FAULT_LIST; break; }
                /* a step after the softmax's: its answers are no longer one an element (NMDT) */
                if (made[e].state != 0ull) { fault_reason = NN__MATRIX__FAULT_DATATYPE; break; }
                fault_reason = nn__products__zzprivate_typed_step(&made[e], &kind, &operand, &steps[steps_at + made[e].steps]);
                if (fault_reason == 0ull && steps[steps_at + made[e].steps].kind == NN__PRODUCTS__STEP_SOFTMAX_PARTIAL) {
                    made[e].state = steps[steps_at + made[e].steps].parameter;   /* the entry's, not a step the bodies run */
                    if (made[e].pairs != 0ull) fault_reason = NN__PRODUCTS__FAULT_LIST;
                    continue;
                }
                if (fault_reason == 0ull) ++made[e].steps;
            }
        }
        steps_at += made[e].steps;
        if (fault_reason == 0ull && made[e].transposed == 0ull && (made[e].a.columns != made[e].b.columns || made[e].out.columns != made[e].b.rows))
            fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
        if (fault_reason == 0ull && (made[e].out.format == NN__DATATYPE_TQINT8 || NN__DATATYPE_IS_TURBOQUANT(made[e].out.format))) {
            made[e].scratch = scratch_bytes;                         /* an offset until the worker's memory is had */
            scratch_bytes += nn__products__zzprivate_on16(made[e].out.rows * made[e].out.columns * 2ull);
        }
        if (fault_reason == 0ull && made[e].state != 0ull) {           /* the softmax's: the scores as floats */
            made[e].scratch = scratch_bytes;
            scratch_bytes += nn__products__zzprivate_on16(made[e].out.rows * made[e].out.columns * 4ull);
            ++table->softmax;
        }
    }
    /* ⚖ §2b: two entries writing the same out are legal only with `accumulate` */
    for (uint64_t e = 0ull; e < count && fault_reason == 0ull; ++e)
        for (uint64_t f = e + 1ull; f < count && fault_reason == 0ull; ++f) {
            /* each out's rows as its view has them: views of one parent's other rows do not meet */
            const uint64_t e_at = made[e].out.at + made[e].out.row_start * made[e].out.stride, f_at = made[f].out.at + made[f].out.row_start * made[f].out.stride;
            const uint64_t e_end = e_at + made[e].out.rows * made[e].out.stride, f_end = f_at + made[f].out.rows * made[f].out.stride;
            if (e_at < f_end && f_at < e_end
                && !(nn__products__zzprivate_has(steps, &made[e], NN__PRODUCTS__STEP_ACCUMULATE) && nn__products__zzprivate_has(steps, &made[f], NN__PRODUCTS__STEP_ACCUMULATE)))
                fault_reason = NN__PRODUCTS__FAULT_LIST;
        }
    void* card = 0;
    const uint64_t card_bytes = entries_bytes + steps_bytes + matrices_bytes + scratch_bytes;
    if (fault_reason == 0ull && !sys__memory__allocate(ctx->family, &card, (size_t)card_bytes)) fault_reason = NN__PRIMITIVES__FAULT_NO_DEVICE;
    if (fault_reason == 0ull) {
        const uint64_t card_at = (uint64_t)(uintptr_t)card;
        for (uint64_t e = 0ull; e < count; ++e)
            if (made[e].out.format == NN__DATATYPE_TQINT8 || NN__DATATYPE_IS_TURBOQUANT(made[e].out.format) || made[e].state != 0ull)
                made[e].scratch += card_at + entries_bytes + steps_bytes + matrices_bytes;
        if (!sys__memory__write(ctx->family, card, made, (size_t)(entries_bytes + steps_bytes + matrices_bytes))) fault_reason = NN__PRIMITIVES__FAULT_NO_DEVICE;
    }
    sys__heap_node* object = fault_reason == 0ull ? sys__heap__make(NN__KIND__PRODUCTS) : 0;
    if (fault_reason == 0ull && object == 0) fault_reason = SYS__OPCODES__FAULT_TYPE;
    if (fault_reason != 0ull) {
        if (card != 0) sys__memory__free(ctx->family, card);
        free(ram);
        return sys__engine__abi__error(fault_reason);
    }
    table->entries = (uint64_t)(uintptr_t)card;
    table->steps = (uint64_t)(uintptr_t)card + entries_bytes;
    table->matrices = (uint64_t)(uintptr_t)card + entries_bytes + steps_bytes;
    table->entries_ram = (uint64_t)(uintptr_t)made;
    table->steps_ram = (uint64_t)(uintptr_t)steps;
    table->matrices_ram = (uint64_t)(uintptr_t)matrices;
    table->count = count;
    table->step_count = step_count;
    table->matrix_count = matrix_count;
    table->caches_ram = (uint64_t)(uintptr_t)caches;
    table->cache_count = cache_count;
    object[1] = sys__heap_node__nothing();
    object[1].dtype = SYS__KIND__VALUE_INT; object[1].num_args = 0u; object[1].op_code = 0ull;
    (void)sys__heap_object__retain(entries);
    object[1].args[NN__PRODUCTS__TABLE] = (uint64_t)(uintptr_t)table;
    object[1].args[NN__PRODUCTS__CARD] = (uint64_t)(uintptr_t)card;
    object[1].args[NN__PRODUCTS__FAMILY] = (uint64_t)ctx->family;
    object[1].args[NN__PRODUCTS__ENTRIES] = entries;
    object[1].args[NN__PRODUCTS__DOORS] = (uint64_t)(uintptr_t)nn;
    ++nn__products__zzprivate_live;
    return sys__heap_object__reference_to(sys__heap__offset(object + 1));   /* the making's hold, the verb's to answer */
}

/* The node holding the words of the typed list an operand names (the node after its head), or 0. */
static inline sys__heap_node* nn__products__zzprivate_typed(const sys__heap_node* operand) {
    if (operand->dtype != SYS__KIND__OBJECT_REFERENCE) return 0;
    sys__heap_node* object = sys__heap__object_full_address(operand->args[0]);
    if (object == 0 || !sys__heap_object__is_type(object, NN__KIND__PRODUCTS)) return 0;
    return object;
}

/* `(nn__products__run list)` — every entry of the list computed: a typed list (`nn__products__of`) by nn's
 * `nn__vector__products`, a list made by `new`, `add` and `step` in one call of the products door; on the worker it was made
 * for. Answers the list. Refused: no such list, an empty one or another worker's (NPLI). */
static sys__heap_node nn_abi__products__run(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    sys__heap_node* typed = nn__products__zzprivate_typed(&argv[0]);
    if (typed != 0) {
        nn__products_table* table = (nn__products_table*)nn__products__zzprivate_ram(typed->args[NN__PRODUCTS__TABLE]);
        if (table == 0 || (const nn__dispatcher*)nn__products__zzprivate_ram(typed->args[NN__PRODUCTS__DOORS]) != nn) {
            return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
        }
        /* ⭐ the length of each KV cache its entries read, stored on the worker where it moved (block 4) */
        const uint64_t* caches = (const uint64_t*)nn__products__zzprivate_ram(table->caches_ram);   /* the process's own memory */
        for (uint64_t c = 0ull; c < table->cache_count; ++c) {
            sys__heap_node* cache = sys__heap__object_full_address(caches[c]);
            if (cache != 0 && sys__heap_object__is_type(cache, NN__KIND__KV_CACHE)) nn__kv_cache__zzpackage_publish(nn, cache);
        }
        nn->nn__vector__products(table, ctx->fault_word);
        return nn_abi__answer__operand(&argv[0]);
    }
    const nn__products__held* held = nn__products__zzprivate_list(&argv[0]);
    if (held == 0 || held->list.count == 0ull || held->nn != nn) return sys__engine__abi__error(NN__PRODUCTS__FAULT_LIST);
    nn->nn__vector__products_tq_tqfp16_fp16(held->list, ctx->fault_word);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(nn__vector__rotate_halves_heads values angles out head_stride rotated)` — every head's first `rotated` halves of an
 * fp16 vector turned pairwise, element `i` with element `i + rotated/2`, by the angles: an fp32 vector of `rotated`, the
 * cosines then the sines; a head `head_stride` halves on, so the heads are the length's. Into `out`, fp16 of its length,
 * which may be `values`. Each head as `nn__vector__rotate_halves` turns a `rotated`-long view of it, in one launch.
 * Refused: a length the heads do not make, an odd `rotated` or one past the stride (NPLN). */
static sys__heap_node nn_abi__vector__rotate_halves_heads(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[3].dtype != SYS__KIND__VALUE_INT || argv[4].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t head_stride = argv[3].args[0], rotated = argv[4].args[0];
    const unsigned halves_index[2] = { 0u, 2u }, angles_index[1] = { 1u };
    uint64_t halves_at[2] = { 0ull, 0ull }, angles_at[1] = { 0ull }, length = 0ull, angles_length = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, halves_index, 2u, NN__DATATYPE_FP16, halves_at, &length);
    if (fault_reason == 0ull)
        fault_reason = nn__vector__zzpackage_operands(argv, angles_index, 1u, NN__DATATYPE_FP32, angles_at, &angles_length);
    if (fault_reason == 0ull && (head_stride == 0ull || rotated == 0ull || rotated % 2ull != 0ull || rotated > head_stride
                                 || length == 0ull || length % head_stride != 0ull || angles_length != rotated))
        fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)halves_at[1], (const uint16_t*)(uintptr_t)halves_at[0], (const float*)(uintptr_t)angles_at[0],
                                  1ull, length / head_stride, head_stride, length, rotated, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(nn__vector__attention_gate attended queries_and_gates out heads head_dimension)` — gated attention's output gate over
 * every head: `out = attended · σ(gate)`, a head's gate the halves after its query in `queries_and_gates` (a head's query,
 * then its gate), the sigmoid rounded to a half before the multiply — `nn__vector__sigmoid` a head at a time, then
 * `nn__vector__pointwise_multiply`, in one launch. `attended` and `out` fp16 of `heads · head_dimension`,
 * `queries_and_gates` of twice that. Answers `out`. Refused: lengths that are not those (NPLN). */
static sys__heap_node nn_abi__vector__attention_gate(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[3].dtype != SYS__KIND__VALUE_INT || argv[4].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t heads = argv[3].args[0], head_dimension = argv[4].args[0];
    const unsigned pair_index[2] = { 0u, 2u }, gate_index[1] = { 1u };
    uint64_t pair_at[2] = { 0ull, 0ull }, gate_at[1] = { 0ull }, length = 0ull, gate_length = 0ull;
    uint64_t fault_reason = nn__vector__zzpackage_operands(argv, pair_index, 2u, NN__DATATYPE_FP16, pair_at, &length);
    if (fault_reason == 0ull) fault_reason = nn__vector__zzpackage_operands(argv, gate_index, 1u, NN__DATATYPE_FP16, gate_at, &gate_length);
    if (fault_reason == 0ull && (heads == 0ull || head_dimension == 0ull || length != heads * head_dimension || gate_length != 2ull * length))
        fault_reason = NN__PRIMITIVES__FAULT_LENGTH;
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__matrix__attention_gate((uint16_t*)(uintptr_t)pair_at[1], (const uint16_t*)(uintptr_t)pair_at[0], (const uint16_t*)(uintptr_t)gate_at[0],
                                   heads, head_dimension, ctx->fault_word);
    return nn_abi__answer__operand(&argv[2]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__products__new)
SYS__ENGINE__ABI__ENTRY(nn_abi__products__add)
SYS__ENGINE__ABI__ENTRY(nn_abi__products__step)
SYS__ENGINE__ABI__ENTRY(nn_abi__products__run)
SYS__ENGINE__ABI__ENTRY(nn_abi__products__of)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__rotate_halves_heads)
SYS__ENGINE__ABI__ENTRY(nn_abi__vector__attention_gate)
SYS__ENGINE__ABI__ENTRY(nn_abi__matrix__view)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_PRODUCTS__ABI_CUH */
