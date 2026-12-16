#ifndef SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_OPCODES_LAYER__ABI__HEADER_CUH
#define SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_OPCODES_LAYER__ABI__HEADER_CUH
/* ERNIE 5.5's layer, in two verbs around its experts; a dense layer; the head. ▶ `layer__abi.cuh`. */
static sys__heap_node ai_baidu__ernie_5_5__before_experts__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__before_experts__zzabi_adapter(sys__heap_node* base, uint64_t form);
static sys__heap_node ai_baidu__ernie_5_5__after_experts__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__after_experts__zzabi_adapter(sys__heap_node* base, uint64_t form);
static sys__heap_node ai_baidu__ernie_5_5__dense_layer__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__dense_layer__zzabi_adapter(sys__heap_node* base, uint64_t form);
static sys__heap_node ai_baidu__ernie_5_5__head__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__head__zzabi_adapter(sys__heap_node* base, uint64_t form);
static sys__heap_node ai_baidu__ernie_5_5__before_experts_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__before_experts_rows__zzabi_adapter(sys__heap_node* base, uint64_t form);
static sys__heap_node ai_baidu__ernie_5_5__after_experts_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__after_experts_rows__zzabi_adapter(sys__heap_node* base, uint64_t form);
static sys__heap_node ai_baidu__ernie_5_5__dense_layer_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__dense_layer_rows__zzabi_adapter(sys__heap_node* base, uint64_t form);
#endif /* SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_OPCODES_LAYER__ABI__HEADER_CUH */
