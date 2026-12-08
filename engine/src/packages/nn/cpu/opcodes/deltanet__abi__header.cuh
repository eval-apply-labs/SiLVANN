#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_DELTANET__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_DELTANET__ABI__HEADER_CUH
/* The DeltaNet state verbs in the ruled shape. ▶ `vector__abi__header.cuh`. */
static sys__heap_node nn_abi__matrix__decay_add_outer(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16(const sys__heap_node* argv, unsigned argc,
                                                                                 sys__engine__ctx* ctx);
static sys__heap_node nn_abi__deltanet__conv_step(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__vector__delta_update_readout_rmsnorm_gate(const sys__heap_node* argv, unsigned argc,
                                                                               sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__decay_add_outer);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__deltanet__conv_step);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__delta_update_readout_rmsnorm_gate);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_DELTANET__ABI__HEADER_CUH */
