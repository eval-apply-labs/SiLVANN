#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_PRODUCTS__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_PRODUCTS__ABI__HEADER_CUH
/* A list of products, made once when a program loads and run in one call a token; and the every-head words a site's
 * products feed. ▶ `products__abi.cuh`. */
#include "../../contracts/objects/products.cuh"
static __device__ SYS__NOINLINE void nn__products__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack);
static sys__heap_node nn_abi__products__new(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__products__new);
static sys__heap_node nn_abi__products__add(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__products__add);
static sys__heap_node nn_abi__products__step(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__products__step);
static sys__heap_node nn_abi__products__run(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__products__run);
static sys__heap_node nn_abi__products__of(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__products__of);
static sys__heap_node nn_abi__vector__rotate_halves_heads(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__rotate_halves_heads);
static sys__heap_node nn_abi__vector__attention_gate(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_gate);
static __device__ SYS__NOINLINE void nn__matrix_view__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack);
static sys__heap_node nn_abi__matrix__view(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__view);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_PRODUCTS__ABI__HEADER_CUH */
