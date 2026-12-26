#ifndef SILVANN__SILICON_FAMILIES_ARM_GB10_OVERRIDES_NN_CUH
#define SILVANN__SILICON_FAMILIES_ARM_GB10_OVERRIDES_NN_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <arm_neon.h>
#include <stdint.h>
#include "../../arm_base/overrides/nn.cuh"   /* the doors every Arm family runs faster: put in first */
#include "int8_mmla.cuh"                       /* fastGEMMint8's tile by `smmla` */

/* ══ nn's DOORS THE DGX SPARK'S GB10 RUNS FASTER — ITS OWN, AFTER arm_base's ══════════════════════════════════════
 * The GB10's processors have what Armv8.2 has not — SVE2, and i8mm's 8-bit matrix products (`smmla`) — and two kinds of
 * core, ten Cortex-X925 and ten Cortex-A725. A door here is theirs; every other is `arm_base`'s, or nn's body. Its own today
 * is a body inside `arm_base`'s doors rather than a door: fastGEMMint8's tile by `smmla` (▶ int8_mmla.cuh), which every
 * int8 GEMM `arm_base` runs takes in place of its `sdot` tile. */

/* arm_base's doors, then the GB10's own over them: the int8 GEMM's body. */
static inline void arm_gb10__override_doors(nn__dispatcher* nn) {
    arm_base__override_doors(nn);
    arm_base__tqint8_gemm_body = arm_gb10__zzpackage_tqint8_gemm_mmla;
}

#endif /* SILVANN__SILICON_FAMILIES_ARM_GB10_OVERRIDES_NN_CUH */
