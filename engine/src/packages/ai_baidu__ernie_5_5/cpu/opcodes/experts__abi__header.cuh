#ifndef SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_OPCODES_EXPERTS__ABI__HEADER_CUH
#define SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_OPCODES_EXPERTS__ABI__HEADER_CUH
/* ERNIE 5.5's routed experts on a worker. ▶ `experts__abi.cuh`. */
static sys__heap_node ai_baidu__ernie_5_5__experts__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__experts__zzabi_adapter(sys__heap_node* base, uint64_t form);
static sys__heap_node ai_baidu__ernie_5_5__experts_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__experts_rows__zzabi_adapter(sys__heap_node* base, uint64_t form);
static sys__heap_node ai_baidu__ernie_5_5__experts_sum__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__experts_sum__zzabi_adapter(sys__heap_node* base, uint64_t form);
static sys__heap_node ai_baidu__ernie_5_5__experts_rows_sum__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static __device__ SYS__NOINLINE void ai_baidu__ernie_5_5__experts_rows_sum__zzabi_adapter(sys__heap_node* base, uint64_t form);

#endif /* SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_OPCODES_EXPERTS__ABI__HEADER_CUH */
