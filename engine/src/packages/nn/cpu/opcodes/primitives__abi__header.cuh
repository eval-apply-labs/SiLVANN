#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_PRIMITIVES__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_PRIMITIVES__ABI__HEADER_CUH
/* The rest of the primitives in the ruled shape — the normalisations. ▶
 * `vector__abi__header.cuh` for the adapter they are reached through and why it is scaffolding. */

static sys__heap_node nn_abi__vector__rmsnorm_fp32_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);

static sys__heap_node nn_abi__vector__rmsnorm(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__rmsnorm);
static sys__heap_node nn_abi__vector__rmsnorm_fp16_fp16_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__rmsnorm_fp16_fp16_fp16);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__rmsnorm_fp32_fp16_fp16);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_PRIMITIVES__ABI__HEADER_CUH */
