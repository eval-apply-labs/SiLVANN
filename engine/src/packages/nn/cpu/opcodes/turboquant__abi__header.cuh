#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_TURBOQUANT__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_TURBOQUANT__ABI__HEADER_CUH
/* TurboQuant's gemv in the ruled shape (its decode and encode: a matrix's, `matrix__abi.cuh`). ▶ `vector__abi__header.cuh`. */
static sys__heap_node nn_abi__turboquant__gemv(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__turboquant__gemv);
static sys__heap_node nn_abi__turboquant__gemv_n(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__turboquant__gemv_n);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_TURBOQUANT__ABI__HEADER_CUH */
