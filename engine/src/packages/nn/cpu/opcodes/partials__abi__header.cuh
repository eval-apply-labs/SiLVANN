#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_PARTIALS__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_PARTIALS__ABI__HEADER_CUH
/* A tensor-parallel group's partial sums, added over the devices' own memory. ▶ `partials__abi.cuh`. */
static sys__heap_node nn_abi__partials__join(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__partials__join);
static inline uint64_t nn__partials__reduce_onto(sys__engine__ctx* ctx, const struct nn__dispatcher* nn, uint64_t group, uint64_t part,
                                                 uint64_t out, uint64_t n, uint64_t residual);
static sys__heap_node nn_abi__vector__partials_reduce(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__partials_reduce);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_PARTIALS__ABI__HEADER_CUH */
