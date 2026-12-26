#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_KV_CACHE__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_KV_CACHE__ABI__HEADER_CUH
/* A KV cache that owns its length, and a head's view of one. ▶ `kv_cache__abi.cuh`. */
#include "../../contracts/objects/kv_cache.cuh"
static __device__ SYS__NOINLINE void nn__kv_cache__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack);
static __device__ SYS__NOINLINE void nn__kv_cache_view__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack);
static sys__heap_node nn_abi__kv_cache__create(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__kv_cache__create);
static sys__heap_node nn_abi__kv_cache__length(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__kv_cache__length);
static sys__heap_node nn_abi__kv_cache__full(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__kv_cache__full);
static sys__heap_node nn_abi__kv_cache__write(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__kv_cache__write);
static sys__heap_node nn_abi__kv_cache__spill(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__kv_cache__spill);
static sys__heap_node nn_abi__kv_cache__hold(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__kv_cache__hold);
static sys__heap_node nn_abi__kv_cache__keys(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__kv_cache__keys);
static sys__heap_node nn_abi__kv_cache__values(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__kv_cache__values);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_KV_CACHE__ABI__HEADER_CUH */
