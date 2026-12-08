#ifndef SILVANN__SILICON_FAMILIES_X86_BASE_UNIT_CUH
#define SILVANN__SILICON_FAMILIES_X86_BASE_UNIT_CUH

/* ══ THE WHOLE OF x86_base, AS ONE TRANSLATION UNIT ══════════════════════════════════════════════════════════════════
 * The processors' family where x86_avx2 cannot run (▶ includes.cuh): x86_avx2's own primitives — its memory, its pool of
 * threads, its file reads — with none of its AVX2 overrides, and a half widened in C where F16C would widen it. Its own
 * overrides are the routed experts' products (NN-252, ▶ ../x86_avx2/overrides/base.cuh): in integers through SSSE3 on
 * every processor it runs on, and in floats through AVX without FMA where the processor has AVX and F16C (the Xeon E5 v2);
 * every other door is nn's generic body. `scripts/build_silicon_families.sh` compiles this with `g++ -march=x86-64-v2` into
 * `libsilvann_x86_base.so`; its doors keep x86_avx2's names (the source's), and it IS x86_base, its number and its name
 * the program sees. A CPU worker on it computes slowly and in full: where there is an integrated GPU, that computes
 * instead (NN-216). */
#include "../../packages/sys/cpu/silicon/environment.cuh"
#define SYS__SILICON_FAMILY__RUNS_ON_HOST_THREADS 1
#define X86_AVX2__NEEDS_AVX2 0                    /* a device on any x86-64-v2 processor */
#define X86_AVX2__F16C 0                          /* a half widened in C */
#include "../x86_avx2/manifest.cuh"               /* the primitives, x86_avx2's */
#include "../../packages/manifest__gpu.cuh"       /* every package's card side, written against them */
#include "../x86_avx2/overrides/base.cuh"         /* the experts' doors it runs faster than the generic body */
#define SYS__SILICON_FAMILY__THIS x86_avx2        /* the doors' names: the source's */
#define SYS__SILICON_FAMILY__IS   x86_base        /* the family it is: its number and its name */
/* the hook is handed every package's door table, by package id; the one this family overrides is nn's */
#define SYS__SILICON_FAMILY__OVERRIDE_DOORS(TABLES)  x86_avx2__override_base_doors((nn__dispatcher*)(uintptr_t)(TABLES)[nn_pkg_id])
#include "../entry.cuh"

#endif /* SILVANN__SILICON_FAMILIES_X86_BASE_UNIT_CUH */
