#ifndef SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_ABI_SURFACE__IMPL_CUH
#define SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_ABI_SURFACE__IMPL_CUH
/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../contracts/abi/cpu.cuh"   /* the call, and — from sys — the table it is described by */

/* No calls of its own for a host language: a program reaches the package through its verbs. */
#ifndef SYS__SILICON__HARNESS
static const sys__abi_surface ai_baidu__ernie_5_5__abi_surface__zzprivate_surface = {
    "ai_baidu__ernie_5_5: ERNIE 5.5's own verbs — a layer's application around its routed experts; nothing to call from a host.",
    0u, 0,
};
extern "C" const sys__abi_surface* ai_baidu__ernie_5_5_abi_surface(void) { return &ai_baidu__ernie_5_5__abi_surface__zzprivate_surface; }
#endif

#endif /* SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_ABI_SURFACE__IMPL_CUH */
