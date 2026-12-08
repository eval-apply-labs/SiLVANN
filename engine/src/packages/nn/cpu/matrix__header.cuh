#ifndef SILVANN__PACKAGES_NN_CPU_MATRIX__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_MATRIX__HEADER_CUH
/* What this file needs, named where a reader — and an editor — can follow it. */

#include "../../sys/contracts/objects/kind.cuh"   /* what a thing IS — the first word of every node */
#include "../../sys/cpu/heap_node__header.cuh"    /* the node a form's arguments arrive in */
#include "../contracts/objects/matrix.cuh"        /* its fields, its datatypes and its fault words */

/* ══ THE MATRIX — ▶ `contracts/objects/matrix.cuh` for what it holds ═══════════════════════════════════════ */

/* What a verb reads of a matrix: its planes' addresses and rooms (each through `room()`, so another worker's is
 * refused there), its shape and its datatype. */
typedef struct {
    uint64_t data_at, data_room, lut_at, lut_room, rows, cols, datatype;
    bool vector;                       /* a TurboQuant vector, which has the matrix's layout: one row */
} nn__matrix__read_out;

/* The matrix — or the TurboQuant vector, `out->vector` — `ref` names, read into `out`: 0, or the refusal —
 * `NN__MATRIX__FAULT_NOT` for anything that is neither, the room's own word for a plane another worker holds. A verb
 * of one of the two kinds refuses the other: a matrix verb is given a matrix, a vector verb a vector. */
static __device__ inline uint64_t nn__matrix__read(const sys__heap_node* ref, nn__matrix__read_out* out);

/* The bytes one row of a matrix takes in its values' plane: TurboQuant's row at its width, or cols halves or floats. */
static __device__ inline uint64_t nn__matrix__row_bytes(uint64_t datatype, uint64_t cols);

/* A matrix — or a TurboQuant vector, `vector` — over the buffer `buffer` names: its values the first `data_bytes`, its
 * scales the `lut_bytes` after them (none where 0), `rows` × `cols` of `datatype`. The object made, with the hold `make`
 * left, or 0; it holds views of the buffer, and the buffer's own holds are untouched. */
static __device__ inline uint64_t nn__matrix__zzpackage_over(const sys__heap_node* buffer, uint64_t data_bytes,
                                                             uint64_t lut_bytes, uint64_t rows, uint64_t cols,
                                                             uint64_t datatype, bool vector);
/* A TurboQuant vector of `length` weights of `datatype` over the buffer `buffer` names — its codes from the start, `codes`
 * bytes, its one fp16 scale after them — into `out`, with the hold `make` left; the hold `buffer` carried is the vector's
 * views' now. 0, or the refusal. `nn__vector__getnew`'s, for a TurboQuant datatype. */
static __device__ inline uint64_t nn__matrix__zzpackage_vector_over(const sys__heap_node* buffer, uint64_t codes,
                                                                    uint64_t length, uint64_t datatype, sys__heap_node* out);
/* What a matrix — or a TurboQuant vector, its layout — hands over when its last hold goes: its two planes' holds, onto the
 * release loop's chain. */
static __device__ SYS__NOINLINE void nn__matrix__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack);

/* `(nn__matrix__create_turboquant codes lut rows columns datatype)` -> a matrix: `rows` × `columns` weights, TurboQuant
 * codes of `datatype` (`nn__matrix__datatype__tq4` …) in `codes`, one fp16 scale a row in `lut`. It holds both;
 * planes too small for the shape are refused (NMPL), a datatype that is no TurboQuant width (NMDT). At 16 bits the
 * code is the weight's own half: `nn__matrix__create_fp16`. */
static __device__ SYS__NOINLINE void nn_abi__matrix__create_turboquant(sys__heap_node* base, uint64_t form);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__create_turboquant);
/* `(nn__matrix__create_fp16 data rows columns)` -> a matrix: `rows` × `columns` halves in `data`, row after row. */
static __device__ SYS__NOINLINE void nn_abi__matrix__create_fp16(sys__heap_node* base, uint64_t form);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__create_fp16);
/* `(nn__matrix__create_tqfp16 data rows columns)` -> a matrix: `rows` × `columns` halves in the pack's rotated basis in
 * `data`, row after row — a tqfp16 vector's heads, seen as the rows they are, with nothing copied. */
static __device__ SYS__NOINLINE void nn_abi__matrix__create_tqfp16(sys__heap_node* base, uint64_t form);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__create_tqfp16);
/* `(nn__matrix__create_fp32 data rows columns)` -> a matrix: `rows` × `columns` floats in `data`, row after row — a state
 * of floats, a DeltaNet layer's, seen as the matrix it is with nothing copied. */
static __device__ SYS__NOINLINE void nn_abi__matrix__create_fp32(sys__heap_node* base, uint64_t form);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__create_fp32);
/* `(nn__vector__matrix_row matrix row)` -> the matrix's row `row` as a vector of its datatype: an fp16 or fp32 row a typed view of
 * the values, a TurboQuant row a TurboQuant vector over views of its codes and its own scale. A row past the last is
 * refused. */
static __device__ SYS__NOINLINE void nn_abi__vector__matrix_row(sys__heap_node* base, uint64_t form);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_row);
/* `(nn__vector__create_turboquant codes scale length datatype)` -> a TurboQuant vector: `length` weights of `datatype` in
 * `codes`, its one fp16 scale in `scale` — the planes where they lie, a rotated KV cache row as its tier keeps it. */
static __device__ SYS__NOINLINE void nn_abi__vector__create_turboquant(sys__heap_node* base, uint64_t form);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__create_turboquant);

#endif /* SILVANN__PACKAGES_NN_CPU_MATRIX__HEADER_CUH */
