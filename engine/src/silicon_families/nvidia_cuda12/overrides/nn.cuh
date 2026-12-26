#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_NN_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_NN_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "kernels.cuh"      /* what the overrides share */
#include "turboquant.cuh"   /* the gemvs, in NN-290's order */
#include "hadamard.cuh"     /* the rotations */
#include "deltanet.cuh"     /* a prompt's rows, either output gate; the gates over rows */
#include "attention.cuh"    /* a prompt's causal attention: the scores on the tensor cores; a latent's; MLA's absorb and expand */
#include "result.cuh"       /* argmax */
#include "expert.cuh"       /* the expert-major GEMM, on the tensor cores */
#include "conv.cuh"         /* a convolution's rows; a short convolution's steps over a chunk */
#include "vector.cuh"       /* a sampler's top k, a scored router's, a group's sum, the repetition penalty */
#include "primitives.cuh"   /* the norms of a row, of rows, of floats; the norm with its rotation */
#include "index.cuh"        /* the indexer's pool scores and top k */
#include "kda.cuh"          /* KDA's steps over a prompt's rows, and a decoded position's step */
#include "hyper.cuh"        /* the hyper-connections' logits and their `pre`, over halves and floats */
#include "gated.cuh"        /* Flash-Next's gated residual: the rank's activation and rotation, the streams' gated mean */
#include "integer.cuh"      /* the routed experts in integers, A at 4 bits: the GEMVs and the prompt's GEMM */
#include "int8_fast.cuh"    /* fastGEMMint8: tqint8 × tqint8 on the tensor cores, nn's bytes */
#include "doors.cuh"        /* into nn's table */

/* ══ ⭐⭐ OVERRIDES — THE DOORS THIS FAMILY RUNS FASTER THAN THE GENERIC BODY ══════════════════════════
 * Each function here has its door's signature and takes its place in nn's table (`nvidia_cuda12__override_doors`, called
 * from `../entry.cuh` once the table is built), in a file a verb group, as nn files its fallbacks. ⛳ EVERY ONE FALLS
 * BACK TO nn's GENERIC DOOR for what it does not cover — another width, codes that are not aligned, columns that are not
 * whole slices — so an override can only ever be faster, never different in what it accepts, and deleting this folder
 * loses nothing but speed. */

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_NN_CUH */
