#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_MATRIX__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_MATRIX__ABI__HEADER_CUH
/* A matrix's conversions, the generic and the typed ones under it, and its datatype, in the ruled shape. ▶ `vector__abi__header.cuh`.
 * The conversions, a word a pair of datatypes (the bodies one each width, `matrix__abi.cuh`):
 * `(nn__matrix__convert_tq1_tqfp16 matrix out)` — a TurboQuant matrix at 1 bit a weight decoded into out,
 *   tqfp16: its rows in the pack's rotated basis, as the codec left them.
 * `(nn__matrix__convert_tq2_tqfp16 matrix out)` — a TurboQuant matrix at 2 bits a weight decoded into out,
 *   tqfp16: its rows in the pack's rotated basis, as the codec left them.
 * `(nn__matrix__convert_tq3_tqfp16 matrix out)` — a TurboQuant matrix at 3 bits a weight decoded into out,
 *   tqfp16: its rows in the pack's rotated basis, as the codec left them.
 * `(nn__matrix__convert_tq4_tqfp16 matrix out)` — a TurboQuant matrix at 4 bits a weight decoded into out,
 *   tqfp16: its rows in the pack's rotated basis, as the codec left them.
 * `(nn__matrix__convert_tq5_tqfp16 matrix out)` — a TurboQuant matrix at 5 bits a weight decoded into out,
 *   tqfp16: its rows in the pack's rotated basis, as the codec left them.
 * `(nn__matrix__convert_tq8_tqfp16 matrix out)` — a TurboQuant matrix at 8 bits a weight decoded into out,
 *   tqfp16: its rows in the pack's rotated basis, as the codec left them.
 * `(nn__matrix__convert_tqfp16_tq4 matrix out)` — tqfp16 rows into a TurboQuant matrix at 4 bits a weight: its
 *   codes and one scale a row.
 * `(nn__matrix__convert_tqfp16_tq8 matrix out)` — tqfp16 rows into a TurboQuant matrix at 8 bits a weight: its
 *   codes and one scale a row.
 * `(nn__matrix__convert_fp16_tqfp16 matrix out)` — an fp16 matrix's rows turned into the pack's rotated basis, out
 *   tqfp16 of its shape.
 * `(nn__matrix__convert_tqfp16_fp16 matrix out)` — a tqfp16 matrix's rows turned back out of the pack's basis, out
 *   fp16 of its shape.
 * The same for a vector — a TurboQuant vector, the matrix's layout, one row — into and from a vector of its length:
 * `(nn__vector__convert_tq1_tqfp16 vector out)` — a TurboQuant vector at 1 bit a weight decoded into out,
 *   tqfp16.
 * `(nn__vector__convert_tq2_tqfp16 vector out)` — a TurboQuant vector at 2 bits a weight decoded into out,
 *   tqfp16.
 * `(nn__vector__convert_tq3_tqfp16 vector out)` — a TurboQuant vector at 3 bits a weight decoded into out,
 *   tqfp16.
 * `(nn__vector__convert_tq4_tqfp16 vector out)` — a TurboQuant vector at 4 bits a weight decoded into out,
 *   tqfp16.
 * `(nn__vector__convert_tq5_tqfp16 vector out)` — a TurboQuant vector at 5 bits a weight decoded into out,
 *   tqfp16.
 * `(nn__vector__convert_tq8_tqfp16 vector out)` — a TurboQuant vector at 8 bits a weight decoded into out,
 *   tqfp16.
 * `(nn__vector__convert_tqfp16_tq4 vector out)` — a tqfp16 vector into a TurboQuant vector at 4 bits a weight:
 *   its codes and its scale — a rotated KV cache element.
 * `(nn__vector__convert_tqfp16_tq8 vector out)` — a tqfp16 vector into a TurboQuant vector at 8 bits a weight:
 *   its codes and its scale — a rotated KV cache element.
 * `(nn__vector__convert_fp16_tqfp16 vector out)` — an fp16 vector turned into the pack's rotated basis, out tqfp16.
 * `(nn__vector__convert_tqfp16_fp16 vector out)` — a tqfp16 vector turned back out of the pack's basis, out fp16.
 * A datatype into itself, a word each — the typed identity copies, so every pair the generic names is a word:
 * `(nn__matrix__convert_fp16_fp16 matrix out)` — an fp16 matrix copied into out, an fp16 matrix of its shape.
 * `(nn__matrix__convert_fp32_fp32 matrix out)` — an fp32 matrix copied into out, an fp32 matrix of its shape.
 * `(nn__matrix__convert_tqfp16_tqfp16 matrix out)` — a tqfp16 matrix copied into out, a tqfp16 matrix of its shape.
 * `(nn__matrix__convert_tq1_tq1 matrix out)` — a TurboQuant matrix at 1 bit a weight copied into out, its codes and its
 *   row scales as they are.
 * `(nn__matrix__convert_tq2_tq2 matrix out)` — a TurboQuant matrix at 2 bits a weight copied into out, its codes and its
 *   row scales as they are.
 * `(nn__matrix__convert_tq3_tq3 matrix out)` — a TurboQuant matrix at 3 bits a weight copied into out, its codes and its
 *   row scales as they are.
 * `(nn__matrix__convert_tq4_tq4 matrix out)` — a TurboQuant matrix at 4 bits a weight copied into out, its codes and its
 *   row scales as they are.
 * `(nn__matrix__convert_tq5_tq5 matrix out)` — a TurboQuant matrix at 5 bits a weight copied into out, its codes and its
 *   row scales as they are.
 * `(nn__matrix__convert_tq8_tq8 matrix out)` — a TurboQuant matrix at 8 bits a weight copied into out, its codes and its
 *   row scales as they are.
 * The generic over them, one verb for both directions — a matrix's, `nn__matrix__convert`, nn's defun (▶ `init.lisp`):
 * `(nn__vector__convert vector out)` — the vector into out, in out's datatype: the conversion the pair of datatypes names.
 * The products — ⚖ 2026-12-06 *"nn__vector__matrix_multiply_vector is good for gemv"* — the typed operators, the generics
 * over them (`nn__vector__matrix_multiply_vector`, `nn__matrix__matrix_multiply`) nn's defuns (▶ `init.lisp`):
 * `(nn__vector__matrix_multiply_vector_tq1_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 1 bit a weight times a
 *   tqfp16 vector, into out, fp16.
 * `(nn__vector__matrix_multiply_vector_tq2_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 2 bits a weight times a
 *   tqfp16 vector, into out, fp16.
 * `(nn__vector__matrix_multiply_vector_tq3_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 3 bits a weight times a
 *   tqfp16 vector, into out, fp16.
 * `(nn__vector__matrix_multiply_vector_tq4_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 4 bits a weight times a
 *   tqfp16 vector, into out, fp16.
 * `(nn__vector__matrix_multiply_vector_tq5_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 5 bits a weight times a
 *   tqfp16 vector, into out, fp16.
 * `(nn__vector__matrix_multiply_vector_tq8_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 8 bits a weight times a
 *   tqfp16 vector, into out, fp16.
 * `(nn__vector__matrix_multiply_vector_fp16_fp16_fp16 weights in out)` — an fp16 matrix times an fp16 vector, into out, fp16.
 * `(nn__vector__matrix_transpose_multiply_vector weights in out)` — the weights' transpose times a vector, into out: the typed
 *   operator the pair of datatypes names.
 * `(nn__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16 weights in out)` — an fp16 matrix's transpose times an fp16
 *   vector, into out, fp16.
 * `(nn__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 1 bit a weight times a
 *   tqfp16 vector in integers (the input and the levels in int8), into out, fp16.
 * `(nn__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 2 bits a weight times a
 *   tqfp16 vector in integers (the input and the levels in int8), into out, fp16.
 * `(nn__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 3 bits a weight times a
 *   tqfp16 vector in integers (the input and the levels in int8), into out, fp16.
 * `(nn__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 4 bits a weight times a
 *   tqfp16 vector in integers (the input and the levels in int8), into out, fp16.
 * `(nn__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 5 bits a weight times a
 *   tqfp16 vector in integers (the input and the levels in int8), into out, fp16.
 * `(nn__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 8 bits a weight times a
 *   tqfp16 vector in integers (the input and the levels in int8), into out, fp16.
 * `(nn__matrix__matrix_multiply_tq1_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 1 bit a weight times a
 *   tqfp16 matrix of inputs, into out, fp16, a row a product.
 * `(nn__matrix__matrix_multiply_tq2_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 2 bits a weight times a
 *   tqfp16 matrix of inputs, into out, fp16, a row a product.
 * `(nn__matrix__matrix_multiply_tq3_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 3 bits a weight times a
 *   tqfp16 matrix of inputs, into out, fp16, a row a product.
 * `(nn__matrix__matrix_multiply_tq4_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 4 bits a weight times a
 *   tqfp16 matrix of inputs, into out, fp16, a row a product.
 * `(nn__matrix__matrix_multiply_tq5_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 5 bits a weight times a
 *   tqfp16 matrix of inputs, into out, fp16, a row a product.
 * `(nn__matrix__matrix_multiply_tq8_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 8 bits a weight times a
 *   tqfp16 matrix of inputs, into out, fp16, a row a product.
 * `(nn__matrix__matrix_multiply_fp16_fp16_fp16 weights in out)` — an fp16 matrix times an fp16 matrix of inputs, into out,
 *   fp16, a row a product. */
static sys__heap_node nn_abi__matrix__convert_tq1_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq1_tqfp16);
static sys__heap_node nn_abi__matrix__convert_tq2_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq2_tqfp16);
static sys__heap_node nn_abi__matrix__convert_tq3_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq3_tqfp16);
static sys__heap_node nn_abi__matrix__convert_tq4_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq4_tqfp16);
static sys__heap_node nn_abi__matrix__convert_tq5_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq5_tqfp16);
static sys__heap_node nn_abi__matrix__convert_tq8_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq8_tqfp16);
static sys__heap_node nn_abi__matrix__convert_tqfp16_tq4(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tqfp16_tq4);
static sys__heap_node nn_abi__matrix__convert_tqfp16_tq8(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tqfp16_tq8);
static sys__heap_node nn_abi__matrix__convert_fp16_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_fp16_tqfp16);
static sys__heap_node nn_abi__matrix__convert_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tqfp16_fp16);
static sys__heap_node nn_abi__matrix__convert_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_fp16_fp16);
static sys__heap_node nn_abi__matrix__convert_fp32_fp32(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_fp32_fp32);
static sys__heap_node nn_abi__matrix__convert_tqfp16_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tqfp16_tqfp16);
static sys__heap_node nn_abi__matrix__convert_tq1_tq1(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq1_tq1);
static sys__heap_node nn_abi__matrix__convert_tq2_tq2(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq2_tq2);
static sys__heap_node nn_abi__matrix__convert_tq3_tq3(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq3_tq3);
static sys__heap_node nn_abi__matrix__convert_tq4_tq4(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq4_tq4);
static sys__heap_node nn_abi__matrix__convert_tq5_tq5(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq5_tq5);
static sys__heap_node nn_abi__matrix__convert_tq8_tq8(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__convert_tq8_tq8);
static sys__heap_node nn_abi__matrix__datatype(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__datatype);
static sys__heap_node nn_abi__matrix__dimensions(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__dimensions);
static sys__heap_node nn_abi__matrix__row_reorder(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__row_reorder);
static sys__heap_node nn_abi__vector__copy_matrix_row(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__copy_matrix_row);
static sys__heap_node nn_abi__matrix__transpose(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__transpose);
static sys__heap_node nn_abi__vector__convert_tq1_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_tq1_tqfp16);
static sys__heap_node nn_abi__vector__convert_tq2_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_tq2_tqfp16);
static sys__heap_node nn_abi__vector__convert_tq3_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_tq3_tqfp16);
static sys__heap_node nn_abi__vector__convert_tq4_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_tq4_tqfp16);
static sys__heap_node nn_abi__vector__convert_tq5_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_tq5_tqfp16);
static sys__heap_node nn_abi__vector__convert_tq8_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_tq8_tqfp16);
static sys__heap_node nn_abi__vector__convert_tqfp16_tq4(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_tqfp16_tq4);
static sys__heap_node nn_abi__vector__convert_tqfp16_tq8(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_tqfp16_tq8);
static sys__heap_node nn_abi__vector__convert_fp16_tqfp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_fp16_tqfp16);
static sys__heap_node nn_abi__vector__convert_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert_tqfp16_fp16);
static sys__heap_node nn_abi__vector__convert(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__convert);
static sys__heap_node nn_abi__matrix__multiply_transpose(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__multiply_transpose);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq1_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_tq1_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq2_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_tq2_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq3_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_tq3_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq4_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_tq4_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq5_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_tq5_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_tq8_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_tq8_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__vector__matrix_transpose_multiply_vector(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_transpose_multiply_vector);
static sys__heap_node nn_abi__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_fp16_fp16_fp16);
static sys__heap_node nn_abi__matrix__matrix_multiply_tq1_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__matrix_multiply_tq1_tqfp16_fp16);
static sys__heap_node nn_abi__matrix__matrix_multiply_tq2_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__matrix_multiply_tq2_tqfp16_fp16);
static sys__heap_node nn_abi__matrix__matrix_multiply_tq3_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__matrix_multiply_tq3_tqfp16_fp16);
static sys__heap_node nn_abi__matrix__matrix_multiply_tq4_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__matrix_multiply_tq4_tqfp16_fp16);
static sys__heap_node nn_abi__matrix__matrix_multiply_tq5_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__matrix_multiply_tq5_tqfp16_fp16);
static sys__heap_node nn_abi__matrix__matrix_multiply_tq8_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__matrix_multiply_tq8_tqfp16_fp16);
static sys__heap_node nn_abi__matrix__matrix_multiply_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__matrix_multiply_fp16_fp16_fp16);
static sys__heap_node nn_abi__matrix__row_replace(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__row_replace);
static sys__heap_node nn_abi__matrix__data_bytes(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__data_bytes);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16);
static sys__heap_node nn_abi__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_MATRIX__ABI__HEADER_CUH */
