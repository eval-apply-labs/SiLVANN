#ifndef SILVANN__PACKAGES_NN_CPU_MATRIX__IMPL_CUH
#define SILVANN__PACKAGES_NN_CPU_MATRIX__IMPL_CUH
/* What this file needs, named where a reader — and an editor — can follow it. */

#include "matrix__header.cuh"                    /* the contract these definitions answer */
#include "primitives__header.cuh"                /* room(), and the view a row is made of */
#include "turboquant__header.cuh"                /* a TurboQuant row's bytes, and the widths the codec defines */
#include "../../sys/cpu/list__header.cuh"        /* a form is a list, and the verb reads its arguments */
#include "../../sys/cpu/heap__header.cuh"        /* an offset to a place */
#include "../../sys/cpu/heap_object__header.cuh" /* asking what kind a reference names; holds taken and given back */
#include "../../sys/cpu/stack__header.cuh"       /* the release loop's chain */
#include "../../sys/cpu/opcodes/opcodes.cuh"     /* how a verb answers, and how it refuses */
#include "../contracts/objects/primitives.cuh"   /* a view's shape */
#include "../contracts/objects/turboquant.cuh"   /* the codec's refusals */

static __device__ inline uint64_t nn__matrix__read(const sys__heap_node* ref, nn__matrix__read_out* out) {
    if (ref->dtype != SYS__KIND__OBJECT_REFERENCE) return NN__MATRIX__FAULT_NOT;
    sys__heap_node* object = sys__heap__object_full_address(ref->args[0]);
    if (object == 0) return NN__MATRIX__FAULT_NOT;
    out->vector = sys__heap_object__is_type(object, NN__KIND__VECTOR);
    if (!out->vector && !sys__heap_object__is_type(object, NN__KIND__MATRIX)) return NN__MATRIX__FAULT_NOT;
    const sys__heap_node data = sys__heap_object__reference_to(object->args[NN__MATRIX__DATA]);
    if (!nn__primitives__room(&data, &out->data_at, &out->data_room)) return nn__primitives__room_refusal(&data, SYS__OPCODES__FAULT_TYPE);
    out->lut_at = 0ull;
    out->lut_room = 0ull;
    if (object->args[NN__MATRIX__LUT] != 0ull) {
        const sys__heap_node lut = sys__heap_object__reference_to(object->args[NN__MATRIX__LUT]);
        if (!nn__primitives__room(&lut, &out->lut_at, &out->lut_room)) return nn__primitives__room_refusal(&lut, SYS__OPCODES__FAULT_TYPE);
    }
    out->rows     = object->args[NN__MATRIX__ROWS];
    out->cols     = object->args[NN__MATRIX__COLS];
    out->datatype = object->args[NN__MATRIX__DATATYPE];
    return 0ull;
}

static __device__ inline uint64_t nn__matrix__row_bytes(uint64_t datatype, uint64_t cols) {
    if (NN__DATATYPE_IS_TURBOQUANT(datatype)) return nn__turboquant__row_bytes(NN__DATATYPE_TURBOQUANT_BITS(datatype), cols);
    if (datatype == NN__DATATYPE_FP16 || datatype == NN__DATATYPE_TQFP16) return cols * 2ull;
    if (datatype == NN__DATATYPE_FP32) return cols * 4ull;
    if (datatype == NN__DATATYPE_TQINT8) return cols;
    return 0ull;
}

static __device__ SYS__NOINLINE void nn__matrix__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack) {
    if (head == 0) return;
    const uint64_t data = head[1].args[NN__MATRIX__DATA], lut = head[1].args[NN__MATRIX__LUT];
    head[1].args[NN__MATRIX__DATA] = 0ull;   /* ⛳ cleared first: a hook must not hand the same hold twice */
    head[1].args[NN__MATRIX__LUT] = 0ull;
    if (data != 0ull) { sys__heap_node reference = sys__heap_object__reference_to(data); sys__stack__transfer(releaser_stack, &reference); }
    if (lut != 0ull)  { sys__heap_node reference = sys__heap_object__reference_to(lut);  sys__stack__transfer(releaser_stack, &reference); }
}

/* A matrix over the objects at `data` and `lut` (0 for none), each held once more: its offset with the hold `make`
 * left to the caller, or 0 when the heap had no room. */
static __device__ inline uint64_t nn__matrix__zzprivate_make(uint64_t data, uint64_t lut, uint64_t rows, uint64_t columns,
                                                             uint64_t datatype, bool vector) {
    sys__heap_node* made = sys__heap__make(vector ? NN__KIND__VECTOR : NN__KIND__MATRIX);
    if (made == 0) return 0ull;
    made[1] = sys__heap_node__nothing();
    made[1].dtype = SYS__KIND__VALUE_INT; made[1].num_args = 0u; made[1].op_code = 0ull;
    (void)sys__heap_object__retain(data);
    if (lut != 0ull) (void)sys__heap_object__retain(lut);
    made[1].args[NN__MATRIX__DATA]     = data;
    made[1].args[NN__MATRIX__LUT]      = lut;
    made[1].args[NN__MATRIX__ROWS]     = rows;
    made[1].args[NN__MATRIX__COLS]     = columns;
    made[1].args[NN__MATRIX__DATATYPE] = datatype;
    return sys__heap__offset(made + 1);
}

static __device__ SYS__NOINLINE void nn_abi__matrix__create_turboquant(sys__heap_node* base, uint64_t form) {
    (void)base;
    if (sys__sublist__length(form) != 6ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY); return; }
    const sys__heap_node codes = sys__sublist__nth(form, 1ull), lut = sys__sublist__nth(form, 2ull);
    const sys__heap_node rows = sys__sublist__nth(form, 3ull), cols = sys__sublist__nth(form, 4ull);
    const sys__heap_node datatype = sys__sublist__nth(form, 5ull);
    uint64_t c_at = 0ull, c_room = 0ull, l_at = 0ull, l_room = 0ull;
    if (rows.dtype != SYS__KIND__VALUE_INT || cols.dtype != SYS__KIND__VALUE_INT || datatype.dtype != SYS__KIND__VALUE_INT) {
        sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE);
        return;
    }
    if (!nn__primitives__room(&codes, &c_at, &c_room)) { sys__opcodes__fails(form, nn__primitives__room_refusal(&codes, SYS__OPCODES__FAULT_TYPE)); return; }
    if (!nn__primitives__room(&lut, &l_at, &l_room)) { sys__opcodes__fails(form, nn__primitives__room_refusal(&lut, SYS__OPCODES__FAULT_TYPE)); return; }
    const uint64_t r = rows.args[0], c = cols.args[0], dt = datatype.args[0];
    if (!NN__DATATYPE_IS_TURBOQUANT(dt) && dt != NN__DATATYPE_TQINT8) { sys__opcodes__fails(form, NN__MATRIX__FAULT_DATATYPE); return; }
    if (r == 0ull || c == 0ull || r > 0xFFFFFFFFull || c > 0xFFFFFFFFull) { sys__opcodes__fails(form, NN__MATRIX__FAULT_SHAPE); return; }
    /* ⛳ DIVISION, NOT MULTIPLICATION, SO NOTHING CAN WRAP INTO THE ROOM — the row walker's own test. A tqint8 row is a byte a
     * column beside an fp32 scale; a TurboQuant row its codes beside an fp16 one. */
    if (r > c_room / nn__matrix__row_bytes(dt, c)) { sys__opcodes__fails(form, NN__MATRIX__FAULT_PLANE); return; }
    if (r > l_room / (dt == NN__DATATYPE_TQINT8 ? 4ull : 2ull)) { sys__opcodes__fails(form, NN__MATRIX__FAULT_PLANE); return; }
    const uint64_t where = nn__matrix__zzprivate_make(codes.args[0], lut.args[0], r, c, dt, false);
    /* The form answers the matrix made, its own hold taken, and the one `make` left goes back. */
    if (where == 0ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
    const sys__heap_node ref = sys__heap_object__reference_to(where);
    sys__opcodes__becomes(form, &ref);
    (void)sys__heap_object__release(where);
}
SYS__ENGINE__FORM__ENTRY(nn_abi__matrix__create_turboquant)

/* A matrix of elements of `datatype` — fp16, tqfp16 or fp32 — over the buffer the form's first argument names: `rows` ×
 * `cols` of them, row after row. The object made, with the hold `make` left, or 0 and the refusal in `fault_reason`. */
static __device__ inline uint64_t nn__matrix__zzprivate_create_elements(uint64_t form, uint64_t datatype,
                                                                       uint64_t* fault_reason) {
    if (sys__sublist__length(form) != 4ull) { *fault_reason = SYS__OPCODES__FAULT_ARITY; return 0ull; }
    const sys__heap_node data = sys__sublist__nth(form, 1ull);
    const sys__heap_node rows = sys__sublist__nth(form, 2ull), cols = sys__sublist__nth(form, 3ull);
    uint64_t at = 0ull, room = 0ull;
    if (rows.dtype != SYS__KIND__VALUE_INT || cols.dtype != SYS__KIND__VALUE_INT) { *fault_reason = SYS__OPCODES__FAULT_TYPE; return 0ull; }
    if (!nn__primitives__room(&data, &at, &room)) { *fault_reason = nn__primitives__room_refusal(&data, SYS__OPCODES__FAULT_TYPE); return 0ull; }
    const uint64_t r = rows.args[0], c = cols.args[0];
    if (r == 0ull || c == 0ull || r > 0xFFFFFFFFull || c > 0xFFFFFFFFull) { *fault_reason = NN__MATRIX__FAULT_SHAPE; return 0ull; }
    if (r > room / (c * NN__DATATYPE_WIDTH(datatype))) {
        *fault_reason = nn__primitives__bounds_fault(&data, NN__MATRIX__FAULT_PLANE);
        return 0ull;
    }
    const uint64_t where = nn__matrix__zzprivate_make(data.args[0], 0ull, r, c, datatype, false);
    if (where == 0ull) *fault_reason = SYS__OPCODES__FAULT_TYPE;
    return where;
}

/* The form answers the matrix made, its own hold taken, and the one `make` left goes back. */
static __device__ SYS__NOINLINE void nn_abi__matrix__create_fp16(sys__heap_node* base, uint64_t form) {
    (void)base;
    uint64_t fault_reason = 0ull;
    const uint64_t where = nn__matrix__zzprivate_create_elements(form, NN__DATATYPE_FP16, &fault_reason);
    if (where == 0ull) { sys__opcodes__fails(form, fault_reason); return; }
    const sys__heap_node ref = sys__heap_object__reference_to(where);
    sys__opcodes__becomes(form, &ref);
    (void)sys__heap_object__release(where);
}
SYS__ENGINE__FORM__ENTRY(nn_abi__matrix__create_fp16)

/* ⚖ 2026-12-06 *"ok and we can also have nn__deltanet which is a child of matrix"*: a state of floats a matrix, so the
 * matrix's methods take it. The form answers the matrix made. */
static __device__ SYS__NOINLINE void nn_abi__matrix__create_fp32(sys__heap_node* base, uint64_t form) {
    (void)base;
    uint64_t fault_reason = 0ull;
    const uint64_t where = nn__matrix__zzprivate_create_elements(form, NN__DATATYPE_FP32, &fault_reason);
    if (where == 0ull) { sys__opcodes__fails(form, fault_reason); return; }
    const sys__heap_node ref = sys__heap_object__reference_to(where);
    sys__opcodes__becomes(form, &ref);
    (void)sys__heap_object__release(where);
}
SYS__ENGINE__FORM__ENTRY(nn_abi__matrix__create_fp32)

static __device__ SYS__NOINLINE void nn_abi__matrix__create_tqfp16(sys__heap_node* base, uint64_t form) {
    (void)base;
    uint64_t fault_reason = 0ull;
    const uint64_t where = nn__matrix__zzprivate_create_elements(form, NN__DATATYPE_TQFP16, &fault_reason);
    if (where == 0ull) { sys__opcodes__fails(form, fault_reason); return; }
    const sys__heap_node ref = sys__heap_object__reference_to(where);
    sys__opcodes__becomes(form, &ref);
    (void)sys__heap_object__release(where);
}
SYS__ENGINE__FORM__ENTRY(nn_abi__matrix__create_tqfp16)

static __device__ SYS__NOINLINE void nn_abi__vector__matrix_row(sys__heap_node* base, uint64_t form) {
    (void)base;
    if (sys__sublist__length(form) != 3ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY); return; }
    const sys__heap_node matrix = sys__sublist__nth(form, 1ull), row = sys__sublist__nth(form, 2ull);
    if (row.dtype != SYS__KIND__VALUE_INT) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
    nn__matrix__read_out m;
    const uint64_t fault_reason = nn__matrix__read(&matrix, &m);
    if (fault_reason != 0ull || m.vector) { sys__opcodes__fails(form, fault_reason != 0ull ? fault_reason : NN__MATRIX__FAULT_NOT); return; }
    const uint64_t i = row.args[0];
    if (i >= m.rows) { sys__opcodes__fails(form, NN__PRIMITIVES__FAULT_BOUNDS); return; }
    const sys__heap_node* object = sys__heap__object_full_address(matrix.args[0]);
    const uint64_t bytes = nn__matrix__row_bytes(m.datatype, m.cols);
    const sys__heap_node data = sys__heap_object__reference_to(object->args[NN__MATRIX__DATA]);
    uint64_t where = 0ull;
    if (NN__DATATYPE_IS_ELEMENT(m.datatype)) {
        /* ⭐ A ROW OF fp16 OR fp32 VALUES IS A VECTOR OF ITS DATATYPE: a typed view of them, as a range is. */
        where = nn__primitives__zzpackage_view(&data, m.data_at, i * bytes, NN__SHAPE_OF_VECTOR(m.datatype, bytes));
    } else {
        /* ⭐ A TURBOQUANT ROW IS A TURBOQUANT VECTOR: views of its codes and of the one half at its index, its scale. */
        const uint64_t data_view = nn__primitives__zzpackage_view(&data, m.data_at, i * bytes, NN__SHAPE_OF_BYTES(bytes));
        uint64_t lut_view = 0ull;
        if (data_view != 0ull && object->args[NN__MATRIX__LUT] != 0ull) {
            const sys__heap_node lut = sys__heap_object__reference_to(object->args[NN__MATRIX__LUT]);
            lut_view = nn__primitives__zzpackage_view(&lut, m.lut_at, i * 2ull, NN__SHAPE_OF_BYTES(2ull));
        }
        const bool whole = data_view != 0ull && (lut_view != 0ull || object->args[NN__MATRIX__LUT] == 0ull);
        where = whole ? nn__matrix__zzprivate_make(data_view, lut_view, 1ull, m.cols, m.datatype, true) : 0ull;
        /* ⛳ THE VECTOR HOLDS ITS VIEWS NOW, so the holds `make` left on them go back — and with no vector, they are the
         * views' last. */
        if (data_view != 0ull) (void)sys__heap_object__release(data_view);
        if (lut_view != 0ull) (void)sys__heap_object__release(lut_view);
    }
    if (where == 0ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
    const sys__heap_node ref = sys__heap_object__reference_to(where);
    sys__opcodes__becomes(form, &ref);
    (void)sys__heap_object__release(where);
}
SYS__ENGINE__FORM__ENTRY(nn_abi__vector__matrix_row)

static __device__ inline uint64_t nn__matrix__zzpackage_over(const sys__heap_node* buffer, uint64_t data_bytes,
                                                             uint64_t lut_bytes, uint64_t rows, uint64_t columns,
                                                             uint64_t datatype, bool vector) {
    uint64_t at = 0ull, room = 0ull;
    if (!nn__primitives__room(buffer, &at, &room) || room < data_bytes + lut_bytes) return 0ull;
    /* fp16 and fp32 values are a vector of their datatype; TurboQuant's codes are bytes only the matrix verbs read */
    const uint64_t shape = NN__DATATYPE_IS_ELEMENT(datatype) ? NN__SHAPE_OF_VECTOR(datatype, data_bytes) : NN__SHAPE_OF_BYTES(data_bytes);
    const uint64_t data_view = nn__primitives__zzpackage_view(buffer, at, 0ull, shape);
    const uint64_t lut_view = data_view != 0ull && lut_bytes != 0ull
        ? nn__primitives__zzpackage_view(buffer, at, data_bytes, NN__SHAPE_OF_BYTES(lut_bytes)) : 0ull;
    const bool whole = data_view != 0ull && (lut_view != 0ull || lut_bytes == 0ull);
    const uint64_t where = whole ? nn__matrix__zzprivate_make(data_view, lut_view, rows, columns, datatype, vector) : 0ull;
    /* ⛳ THE OBJECT HOLDS ITS VIEWS AND THE VIEWS THE BUFFER: the holds `make` left on the views go back. */
    if (data_view != 0ull) (void)sys__heap_object__release(data_view);
    if (lut_view != 0ull) (void)sys__heap_object__release(lut_view);
    return where;
}

static __device__ inline uint64_t nn__matrix__zzpackage_vector_over(const sys__heap_node* buffer, uint64_t codes,
                                                                    uint64_t length, uint64_t datatype, sys__heap_node* out) {
    const uint64_t where = nn__matrix__zzpackage_over(buffer, codes, 2ull, 1ull, length, datatype, true);
    /* ⛳ THE TAKE'S HOLD GOES BACK: the vector's views hold the buffer now — and with no vector, it was the last. */
    (void)sys__heap_object__release(buffer->args[0]);
    if (where == 0ull) return SYS__OPCODES__FAULT_TYPE;
    *out = sys__heap_object__reference_to(where);
    return 0ull;
}

static __device__ SYS__NOINLINE void nn_abi__vector__create_turboquant(sys__heap_node* base, uint64_t form) {
    (void)base;
    if (sys__sublist__length(form) != 5ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_ARITY); return; }
    const sys__heap_node codes = sys__sublist__nth(form, 1ull), scale = sys__sublist__nth(form, 2ull);
    const sys__heap_node length = sys__sublist__nth(form, 3ull), datatype = sys__sublist__nth(form, 4ull);
    uint64_t c_at = 0ull, c_room = 0ull, s_at = 0ull, s_room = 0ull;
    if (length.dtype != SYS__KIND__VALUE_INT || datatype.dtype != SYS__KIND__VALUE_INT) {
        sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE);
        return;
    }
    if (!nn__primitives__room(&codes, &c_at, &c_room)) { sys__opcodes__fails(form, nn__primitives__room_refusal(&codes, SYS__OPCODES__FAULT_TYPE)); return; }
    if (!nn__primitives__room(&scale, &s_at, &s_room)) { sys__opcodes__fails(form, nn__primitives__room_refusal(&scale, SYS__OPCODES__FAULT_TYPE)); return; }
    const uint64_t n = length.args[0], dt = datatype.args[0];
    if (!NN__DATATYPE_IS_TURBOQUANT(dt) && dt != NN__DATATYPE_TQINT8) { sys__opcodes__fails(form, NN__MATRIX__FAULT_DATATYPE); return; }
    if (n == 0ull || n > 0xFFFFFFFFull) { sys__opcodes__fails(form, NN__MATRIX__FAULT_SHAPE); return; }
    if (c_room < nn__matrix__row_bytes(dt, n) || s_room < (dt == NN__DATATYPE_TQINT8 ? 4ull : 2ull)) {
        sys__opcodes__fails(form, NN__MATRIX__FAULT_PLANE);
        return;
    }
    const uint64_t where = nn__matrix__zzprivate_make(codes.args[0], scale.args[0], 1ull, n, dt, true);
    /* The form answers the vector made, its own hold taken, and the one `make` left goes back. */
    if (where == 0ull) { sys__opcodes__fails(form, SYS__OPCODES__FAULT_TYPE); return; }
    const sys__heap_node ref = sys__heap_object__reference_to(where);
    sys__opcodes__becomes(form, &ref);
    (void)sys__heap_object__release(where);
}
SYS__ENGINE__FORM__ENTRY(nn_abi__vector__create_turboquant)

#endif /* SILVANN__PACKAGES_NN_CPU_MATRIX__IMPL_CUH */
