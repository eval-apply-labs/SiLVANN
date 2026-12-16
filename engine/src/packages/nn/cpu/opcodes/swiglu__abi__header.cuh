#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_SWIGLU__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_SWIGLU__ABI__HEADER_CUH
/* The SwiGLU combine in the ruled shape. ▶ `vector__abi__header.cuh`. */
static sys__heap_node nn_abi__swiglu__combine(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__swiglu__combine);
static sys__heap_node nn_abi__vector__silu_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__silu_multiply);
static sys__heap_node nn_abi__vector__clamp_silu_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__clamp_silu_multiply);
static sys__heap_node nn_abi__vector__softcap_silu_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__softcap_silu_multiply);
static sys__heap_node nn_abi__matrix__softcap_silu_multiply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__softcap_silu_multiply);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_SWIGLU__ABI__HEADER_CUH */
