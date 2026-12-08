#ifndef SILVANN__SILICON_FAMILIES_HOST_MANIFEST_CUH
#define SILVANN__SILICON_FAMILIES_HOST_MANIFEST_CUH

/* ══ host — ITS ANSWERS TO EVERY PACKAGE IT SUPPORTS ══════════════════════════════════════════════════
 * ⚖ *"only through a manifest so i dont have to keep track of them"*. One `<package>.cuh` per package this
 * family answers, and nothing else: whoever compiles the family includes this file and never names what
 * is in it, so a package the family comes to support is added here and nowhere else. */
#include "sys.cuh"   /* sys's doors */
/* nn's primitives are nn's own here, every one: the host runs a body as one lane of one block, libm's arithmetic —
 * nn's base (`packages/nn/gpu/silicon.cuh`). */

#endif /* SILVANN__SILICON_FAMILIES_HOST_MANIFEST_CUH */
