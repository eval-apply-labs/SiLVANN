#ifndef SILVANN__SILICON_FAMILIES_INTEL_OPENCL1_IGPU_UNIT_CUH
#define SILVANN__SILICON_FAMILIES_INTEL_OPENCL1_IGPU_UNIT_CUH

/* ══ THE WHOLE OF intel_opencl1_igpu, AS ONE TRANSLATION UNIT ═════════════════════════════════════════════
 * `scripts/build_silicon_families.sh` compiles this with the host's C++ compiler into `libsilvann_intel_opencl1_igpu.so`,
 * linked against the OpenCL loader: the OpenCL 1.2 families' answers (`khronos_opencl1_base`), every package's host side
 * of its card work, and the one entry point. The kernels are not in it as code — they are OpenCL C 1.2, generated beside
 * it (`scripts/opencl1_kernel_source.py`) and carried as a string.
 * ⛳ `SYS__SILICON_FAMILY__KERNELS_BY_NAME` IS WHAT MAKES THAT SO: nn's doors then compile no kernel and
 *   launch by name. `environment.cuh` comes first, as in every host translation unit, because it is what
 *   defines `__device__` away. Its overrides launch kernels of the same program by name too. */
#include "../../packages/sys/cpu/silicon/environment.cuh"
#define SYS__SILICON_FAMILY__KERNELS_BY_NAME 1
#include "includes.cuh"                           /* this family's cards — Intel's */
/* ⭐ BUILT FROM `khronos_opencl1_base` (▶ its manifest): the source's answers, this family's cards and name; no card of
 *   its takes the read-only arenas, NVIDIA's (▶ the base's nn.cuh) */
#define KHRONOS_OPENCL1_BASE__TAKES(card)  intel_opencl1_igpu__includes(card)
#define KHRONOS_OPENCL1_BASE__NAME         "intel_opencl1_igpu"
#define KHRONOS_OPENCL1_BASE__READ_ONLY_NV_BELOW  0u   /* none */
/* ⭐ EVERY FUNCTION OF THE PROGRAM INLINED: Intel's compiler leaves kernels out of the whole program where it keeps nn's row
 *   product a function of its own (▶ `scripts/opencl1_kernel_source.py`'s `INLINE`); and THE PRODUCTS' LEVELS HELD in the
 *   block's shared memory, which Intel's card reads a lookup from many times faster than from its memory (`LEVELS_HELD`) */
/* ⭐ AND BUFFERS PAST 4 GiB, Intel's way, as `intel_opencl2`'s: the buffer asked for with `CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL`
 *   (bit 23) where it is larger than the card's largest, and the kernels built for such buffers. `MEASURED` on a Rocket Lake's
 *   UHD P750 (measurements/2026-11-25_nn214_intel_opencl_phoenixnap.md): without them, Inkling 2 Mini's experts on the card
 *   refused at the boot — "would not allocate the pool" (its largest allocation 4 GiB). */
#define KHRONOS_OPENCL1_BASE__LARGE_FLAG           (1u << 23)
/* ⭐ AND THE PRODUCTS READ WIDE, as NVIDIA's: a lane sixteen bytes of a row, a run sixteen lanes (▶ the base's kernels.cuh). In
 *   nn's order the narrow read takes the general loop, and on the Arc Pro B70 it lost to the wide one's own: `MEASURED`
 *   amtl-b70-01 (measurements/2026-12-19_nn290_opencl1_arc_b70.md), the 4B's decode GEMV 131.6 µs narrow, 108.7 wide — the
 *   same bytes either way (the same 64 partials and tree). */
#define KHRONOS_OPENCL1_BASE__GEMV_NARROW          0
/* ⭐ AND A RUN TWO ROWS AT MOST: `MEASURED` amtl-b70-01 (measurements/2026-12-20_nn310_opencl1_decode_b70.md, `gemv_rows.sh`), the
 *   Qwen 3.5 4B's decode with the GEMV's runs forced, profiled: 55.8 and 55.9 tokens/s at two rows a run, 51.5 and 51.7 at four,
 *   53.3 and 53.4 as the base's door chose (four from 2,048 rows) — each row's sum the same bytes either way */
#define KHRONOS_OPENCL1_BASE__GEMV_FOUR            0xFFFFFFFFu
#define KHRONOS_OPENCL1_BASE__GEMV_SUM_FOUR        0xFFFFFFFFu
/* ⭐ AND A CALL'S WIDER MATRICES FIRST (▶ the base's doors.cuh): `MEASURED` on the Arc Pro B70
 *   (measurements/2026-12-20_intel_gemv_tune_b70.md), the 35B's experts' gates and ups with the shared expert's at 8 bits after
 *   eight at 4 */
#define KHRONOS_OPENCL1_BASE__GROUPS_HEAVY_FIRST   1
#define KHRONOS_OPENCL1_BASE__BUILD_OPTIONS        " -D KHRONOS_OPENCL1_BASE__INLINE=__attribute__((always_inline))" \
                                                   " -D KHRONOS_OPENCL1_BASE__LEVELS_HELD"
/* …the option for buffers past 4 GiB asked of the compiler first, and the program built without it where the compiler does
 *   not take it — an older driver's — its card then holding no buffer past its largest (▶ the base's nn.cuh) */
#define KHRONOS_OPENCL1_BASE__BUILD_OPTIONS_LARGE  " -cl-intel-greater-than-4GB-buffer-required"
/* …and the large register file for the kernels the family lists (▶ the base's nn.cuh, overrides/kernels.cuh's LARGE_REGISTER_ROWS) */
#define KHRONOS_OPENCL1_BASE__LARGE_REGISTERS      " -cl-intel-256-GRF-per-thread"
#include "../khronos_opencl1_base/manifest.cuh"   /* the answers to every package the OpenCL 1.2 families support */
#include "../../packages/manifest__gpu.cuh"       /* every package's card side, written against them */
#include "../khronos_opencl1_base/overrides/nn.cuh"   /* the doors run faster than the generic body */
#define SYS__SILICON_FAMILY__THIS khronos_opencl1_base   /* the doors' names: the source's */
#define SYS__SILICON_FAMILY__IS   intel_opencl1_igpu     /* the family it is: its number and its name */
/* the hook is handed every package's door table, by package id; the one this family overrides is nn's */
#define SYS__SILICON_FAMILY__OVERRIDE_DOORS(TABLES)  khronos_opencl1_base__override_doors((nn__dispatcher*)(uintptr_t)(TABLES)[nn_pkg_id])
#include "../entry.cuh"

#endif /* SILVANN__SILICON_FAMILIES_INTEL_OPENCL1_IGPU_UNIT_CUH */
