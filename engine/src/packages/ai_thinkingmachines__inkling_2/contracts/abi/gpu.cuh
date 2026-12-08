#ifndef SILVANN__PACKAGES_AI_THINKINGMACHINES__INKLING_2_CONTRACTS_ABI_GPU_CUH
#define SILVANN__PACKAGES_AI_THINKINGMACHINES__INKLING_2_CONTRACTS_ABI_GPU_CUH
/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
/* ══ ai_thinkingmachines__inkling_2's DOORS — NONE ══════════════════════════════════════════════════════════════════
 * Its verbs launch nn's doors. The table still exists, holding only its size, because every listed package has one
 * in each family. */
#define ai_thinkingmachines__inkling_2__CONTRACT__DOORS(X, PKG)
#ifndef __OPENCL_C_VERSION__
typedef struct ai_thinkingmachines__inkling_2__dispatcher {
    uint32_t size;                                   /* sizeof this table as the family built it */
} ai_thinkingmachines__inkling_2__dispatcher;
#endif

#endif /* SILVANN__PACKAGES_AI_THINKINGMACHINES__INKLING_2_CONTRACTS_ABI_GPU_CUH */
