#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_MLP__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_MLP__ABI__HEADER_CUH
/* A dense MLP in the ruled shape. ▶ `mlp__abi.cuh`. */
static sys__heap_node nn_abi__vector__mlp(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__mlp);
static sys__heap_node nn_abi__matrix__mlp(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__mlp);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_MLP__ABI__HEADER_CUH */
