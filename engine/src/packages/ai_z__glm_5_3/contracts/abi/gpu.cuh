#ifndef SILVANN__PACKAGES_AI_Z__GLM_5_3_CONTRACTS_ABI_GPU_CUH
#define SILVANN__PACKAGES_AI_Z__GLM_5_3_CONTRACTS_ABI_GPU_CUH
/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
/* ══ ai_z__glm_5_3's DOORS — NONE ══════════════════════════════════════════════════════════════════════════════
 * Its verbs launch nn's doors. The table still exists, holding only its size, because every listed package has one
 * in each family. */
#define ai_z__glm_5_3__CONTRACT__DOORS(X, PKG)
#ifndef __OPENCL_C_VERSION__
typedef struct ai_z__glm_5_3__dispatcher {
    uint32_t size;                                   /* sizeof this table as the family built it */
} ai_z__glm_5_3__dispatcher;
#endif

#endif /* SILVANN__PACKAGES_AI_Z__GLM_5_3_CONTRACTS_ABI_GPU_CUH */
