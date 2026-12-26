#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_RESULT__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_RESULT__ABI__HEADER_CUH
/* The three verbs that answer a value, and the one that reads it, in the ruled shape. ▶
 * `vector__abi__header.cuh`, and `contracts/objects/result.cuh` for the word they share. */
static sys__heap_node nn_abi__result__dot_product(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__result__element_at(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__result__read(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__result__argmax(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__result__argmax);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__result__dot_product);
static sys__heap_node nn_abi__result__argmax_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__result__argmax_fp16);
static sys__heap_node nn_abi__result__dot_product_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__result__dot_product_fp16_fp16);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__result__element_at);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__result__read);
static sys__heap_node nn_abi__result__draw(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__result__draw);
static sys__heap_node nn_abi__buffer__copy(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__buffer__copy);
static sys__heap_node nn_abi__buffer__read_file(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__buffer__read_file);
static sys__heap_node nn_abi__vector__fill_random(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__fill_random);
static sys__heap_node nn_abi__vector__fill(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__fill);
static sys__heap_node nn_abi__vector__signs_from_bits(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__signs_from_bits);
static sys__heap_node nn_abi__vector__angle_rows(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__angle_rows);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_RESULT__ABI__HEADER_CUH */
