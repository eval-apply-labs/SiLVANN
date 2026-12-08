#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_EXPERT__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_EXPERT__ABI__HEADER_CUH
/* The full-precision expert matvec in the ruled shape. ▶ `vector__abi__header.cuh`. */
static sys__heap_node nn_abi__expert__multiply_fp16(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__expert__multiply_fp16);
/* The LRU's miss count. ▶ `expert__abi.cuh`. */
static sys__heap_node nn_abi__element_cache__counter(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__element_cache__counter);
/* The LRU's words. ▶ `expert__abi.cuh`. */
static sys__heap_node nn_abi__element_cache__request(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__element_cache__prefetch(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__element_cache__settle(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__element_cache__request);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__element_cache__prefetch);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__element_cache__settle);
/* A card's tier given its share of a prompt chunk. ▶ `expert__abi.cuh`. */
static sys__heap_node nn_abi__expert_tier__note(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__expert_tier__note);
/* The CPUs done: the promotions held back go. ▶ `expert__abi.cuh`. */
static sys__heap_node nn_abi__expert_tier__written(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__expert_tier__written);

/* Slots lent to a collection, and how many are live (NN-93). ▶ `expert__abi.cuh`. */
static sys__heap_node nn_abi__element_cache__borrow(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__element_cache__borrow);
static sys__heap_node nn_abi__element_cache__borrowed_in_use(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__element_cache__borrowed_in_use);
static sys__heap_node nn_abi__expert_tier__register(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__expert_tier__register);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_EXPERT__ABI__HEADER_CUH */
