#ifndef SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_NN_CUH
#define SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_NN_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include "sys.cuh"                      /* the contexts, the queues and the arenas */
#include "../../packages/nn/contracts/abi/gpu.cuh"   /* what is answered here */

/* ══ nn's REQUESTS, ANSWERED — khronos_opencl1_base ════════════════════════════════════════════════════════
 *
 * ⭐ THE KERNELS ARE OPENCL C 1.2, GENERATED FROM THE SAME ROWS AS EVERY OTHER FAMILY'S. The build
 *   (`scripts/opencl1_kernel_source.py`) flattens what a family's binary takes of nn — the compute bodies
 *   in `kernels/kernels.cuh` and the helpers before them — works out the space of every pointer in it, and
 *   writes one `__kernel` per row of nn's door list, running the body its `__RUNS` line names. The source
 *   rides inside this binary as a string and the runtime compiles it for the card the first time a kernel is
 *   launched. Every door runs nn's own body but the overrides', whose kernels the build writes into the same program
 *   from `overrides/kernels.cuh`.
 * ⛳ EVERY POINTER ARGUMENT IS PASSED AS ITS ADDRESS, A 64-BIT NUMBER — an arena and an offset (`sys.cuh`) —
 *   and the door already hands the launch each argument's width, so the launch sets each argument by its
 *   bytes and never needs to know which were pointers.
 * ⛳ AND AFTER THEM, THE CARD'S ARENAS, one buffer argument each and null where a slot is empty: the kernel
 *   turns an address into its arena's pointer plus the offset. A kernel object keeps its arguments, so the
 *   arenas are set again only when the card's have changed since that kernel last had them.
 * ⭐ ON A CARD THAT CACHES ONLY A READ IT KNOWS IS READ-ONLY, THE ARENAS TWICE: an NVIDIA card before Volta (compute
 *   capability 6 and under) keeps a read of its memory in the lanes' cache only through the read-only path, which its
 *   compiler takes only for a `const restrict` kernel argument — never for an arena chosen by an index. The family built
 *   from this source says which of its cards take them (`KHRONOS_OPENCL1_BASE__READ_ONLY_NV_BELOW`: `nvidia_opencl1` 8,
 *   `intel_opencl1_igpu` 0, none); such a card's program is built with `KHRONOS_OPENCL1_BASE__READ_ONLY`, and the
 *   kernels `overrides/kernels.cuh` names read-only take the arenas a second time as such arguments
 *   (`scripts/opencl1_kernel_source.py`); the launch hands every argument past the door's its arena, as many sets as the
 *   kernel has. `MEASURED` on a rented GTX 1080 Ti (vast.ai, driver
 *   580.178.04): the 4-bit GEMV's loop 12.3 GB/s of codes through the arenas, 68.6-70.5 through read-only ones
 *   (measurements/2026-11-09_ocl1_pascal_read_only.md).
 * ⛳ AN ARGUMENT INSIDE MAPPED RAM brings the program's copy to the card first (`sys.cuh`). */

/* nn's kernels as OpenCL C 1.2, one string, and how many kernels it holds. ⛳ DEFINED BY THE BUILD, NOT HERE:
 * `scripts/opencl1_kernel_source.py` writes them into a C file beside this binary's translation unit. */
extern "C" const char khronos_opencl1_base__kernel_source[];
extern "C" const unsigned khronos_opencl1_base__kernel_count;
/* …and the kernels the family builds a second time with the large register file (overrides/kernels.cuh's
 * `LARGE_REGISTER_ROWS`), their names, the list ended by a null */
extern "C" const char* const khronos_opencl1_base__large_register_kernels[];

typedef struct khronos_opencl1_base__kernel {
    const char* name;
    cl_kernel   kernel;
    uint64_t    generation;          /* the card's arenas as this kernel was last handed them; all ones: never */
    cl_uint     args;                /* its arguments: the door's, then the arenas once or twice */
} khronos_opencl1_base__kernel;

/* ⛳ ONE PROGRAM AND ONE SET OF KERNELS PER CARD, because each card has its own context (`sys.cuh`) and a
 *   program belongs to one. The table is made with the program. */
static cl_program               khronos_opencl1_base__zzprivate_program[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
static bool                     khronos_opencl1_base__zzprivate_tried[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
static khronos_opencl1_base__kernel* khronos_opencl1_base__zzprivate_kernels[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
static uint32_t                 khronos_opencl1_base__zzprivate_kernel_count[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
/* ⭐ A SECOND PROGRAM FOR THE KERNELS THAT SPILL IN THE SMALL REGISTER FILE (⚖ 12-21 the architect: *"large registers per kernel:
 *   approved … a second program build for a named list"*): the same source and options with the family's
 *   `KHRONOS_OPENCL1_BASE__LARGE_REGISTERS` (Intel's `-cl-intel-256-GRF-per-thread`), built on the first use of such a kernel; a
 *   compiler that refuses it leaves those kernels on the program as built. The large file halves the threads a unit holds, so
 *   only a kernel that spills without it is listed (`MEASURED` on the B70: DeltaNet's steps 477 → 195 ms of the 4B's prompt, where
 *   the program-wide switch also cost the causal scores 2.2x; measurements/2026-12-21_six_int8_xmx_b70.md). */
static cl_program               khronos_opencl1_base__zzprivate_program_large[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
static bool                     khronos_opencl1_base__zzprivate_large_tried[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
static char                     khronos_opencl1_base__zzprivate_options[KHRONOS_OPENCL1_BASE__DEVICES_MAX][512];

/* Whether a card takes the read-only arenas (▶ above): an NVIDIA card whose compute capability is below the building
 * family's `KHRONOS_OPENCL1_BASE__READ_ONLY_NV_BELOW` — any other card's query answers nothing. */
/* What a family adds to the program's build options, after `-cl-std=CL1.2` (▶ intel_opencl1_igpu/unit.cuh): nothing by default. */
#ifndef KHRONOS_OPENCL1_BASE__BUILD_OPTIONS
#define KHRONOS_OPENCL1_BASE__BUILD_OPTIONS ""
#endif
/* …and an option for buffers past the card's largest, asked first and left out where the compiler refuses the program
 *   with it (▶ intel_opencl1_igpu/unit.cuh): nothing by default. */
#ifndef KHRONOS_OPENCL1_BASE__BUILD_OPTIONS_LARGE
#define KHRONOS_OPENCL1_BASE__BUILD_OPTIONS_LARGE ""
#endif
#ifndef KHRONOS_OPENCL1_BASE__READ_ONLY_NV_BELOW
#error "a family built from khronos_opencl1_base says which cards take the read-only arenas: define KHRONOS_OPENCL1_BASE__READ_ONLY_NV_BELOW (0: none)"
#endif
static inline bool khronos_opencl1_base__zzprivate_read_only(cl_device_id d) {
    cl_uint major = 0u;
    bool read_only = clGetDeviceInfo(d, KHRONOS_OPENCL1_BASE__NV_MAJOR, sizeof major, &major, 0) == CL_SUCCESS
                  && major < (cl_uint)KHRONOS_OPENCL1_BASE__READ_ONLY_NV_BELOW;
    return read_only;
}

/* Whether a card has `dp4a` (NN-272's A, ▶ kernels.cuh): an NVIDIA card from compute capability 6.1 — any other card's
 * query answers nothing. */
static inline bool khronos_opencl1_base__zzprivate_dp4a(cl_device_id d) {
    cl_uint major = 0u, minor = 0u;
    return clGetDeviceInfo(d, KHRONOS_OPENCL1_BASE__NV_MAJOR, sizeof major, &major, 0) == CL_SUCCESS
        && clGetDeviceInfo(d, KHRONOS_OPENCL1_BASE__NV_MINOR, sizeof minor, &minor, 0) == CL_SUCCESS
        && (major > 6u || (major == 6u && minor >= 1u));
}

/* Whether `name` is in a card's extensions list, a whole word. */
static inline bool khronos_opencl1_base__zzprivate_extension(const char* list, const char* name) {
    const size_t n = strlen(name);
    for (const char* at = strstr(list, name); at; at = strstr(at + 1, name))
        if ((at == list || at[-1] == ' ') && (at[n] == ' ' || at[n] == 0)) return true;
    return false;
}
/* Whether a card's OpenCL has Intel's sub-groups of a size a kernel may require (the GEMV's run of 16 one sub-group, ▶
 * overrides/kernels.cuh's `SUB_GROUP_16_ROWS`): its extensions name `cl_intel_subgroups` and `cl_intel_required_subgroup_size`,
 * each a whole word. A card whose compiler refuses the program with them has it built without. */
static inline bool khronos_opencl1_base__zzprivate_sub_groups(cl_device_id d) {
    size_t n = 0u;
    if (clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, 0, 0, &n) != CL_SUCCESS || n == 0u) return false;
    char* list = (char*)calloc(n + 1u, 1u);
    bool sub_groups = list && clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, n, list, 0) == CL_SUCCESS
                   && khronos_opencl1_base__zzprivate_extension(list, "cl_intel_subgroups")
                   && khronos_opencl1_base__zzprivate_extension(list, "cl_intel_required_subgroup_size");
    free(list);
    return sub_groups;
}
/* …and whether the card's compiler refused the program with them, so it is built without */
static bool khronos_opencl1_base__zzprivate_sub_groups_refused[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
/* Whether the card offers Intel's 2D block reads (`cl_intel_subgroup_2d_block_io`): the fast GEMM's A side read 8 rows by 16
 * halves a message where it does (▶ the generator's `xmx_fast_wide`). */
static inline bool khronos_opencl1_base__zzprivate_block2d(cl_device_id d) {
    size_t n = 0u;
    if (clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, 0, 0, &n) != CL_SUCCESS || n == 0u) return false;
    char* list = (char*)calloc(n + 1u, 1u);
    const bool yes = list && clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, n, list, 0) == CL_SUCCESS
                  && khronos_opencl1_base__zzprivate_extension(list, "cl_intel_subgroup_2d_block_io");
    free(list);
    return yes;
}
/* Whether a card has Intel's matrix engines as OpenCL C reaches them (NN-272's A, ▶ kernels.cuh's XMX GEMM): its extensions
 * name `cl_intel_subgroup_matrix_multiply_accumulate`, `cl_intel_required_subgroup_size` and `cl_intel_subgroups_short` (the fast
 * GEMM's block reads), each a whole word. `REASONED`
 * from the extension's specification: its int8 product-sum at a sub-group of 16 is an integer's, and the bench holds the
 * kernels against nn's A body to the byte on every card the family has run them on (the Arc Pro B70, ▶
 * measurements/2026-12-19_arc_xmx_gemm_b70.md). A card whose compiler refuses the program with them has it built without. */
static inline bool khronos_opencl1_base__zzprivate_xmx(cl_device_id d) {
    size_t n = 0u;
    if (clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, 0, 0, &n) != CL_SUCCESS || n == 0u) return false;
    char* list = (char*)calloc(n + 1u, 1u);
    bool xmx = list && clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, n, list, 0) == CL_SUCCESS
            && khronos_opencl1_base__zzprivate_extension(list, "cl_intel_subgroup_matrix_multiply_accumulate")
            && khronos_opencl1_base__zzprivate_extension(list, "cl_intel_required_subgroup_size")
            && khronos_opencl1_base__zzprivate_extension(list, "cl_intel_subgroups_short");
    free(list);
    return xmx;
}
/* Whether the bound card's program was built with the matrix engines' kernels (▶ above): what the A GEMM's doors ask. */
static bool khronos_opencl1_base__zzprivate_xmx_built[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
/* …and with Intel's 2D block reads (▶ `khronos_opencl1_base__zzprivate_block2d`): what fastGEMMint8's door asks */
static bool khronos_opencl1_base__zzprivate_block2d_built[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
/* …and whether its compiler refused the program with them, so it is built without */
static bool khronos_opencl1_base__zzprivate_xmx_refused[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
/* …and whether the program built without the matrix engines and with the sub-groups was tried, so a compiler refusing the
 * sub-groups alone is tried with the matrix engines alone (▶ `program_up`) */
static bool khronos_opencl1_base__zzprivate_xmx_alone_tried[KHRONOS_OPENCL1_BASE__DEVICES_MAX];

/* Whether a card divides (and takes a square root) correctly rounded when asked: OpenCL C 1.2 lets a float division be
 *   2.5 ulp off, which leaves a SiLU's `x / (1 + e)` an ulp from nn's host body — nn's activations are a CPU's bits
 *   (`MEASURED` the Precision, RTX 5060 Ti through NVIDIA's OpenCL, `BENCH_ACTIVATIONS_ONLY=1`: 3 of 5 activations 1 ulp
 *   off without the option, 5 of 5 nn's bytes with it). A card that cannot is built as before. */
static inline bool khronos_opencl1_base__zzprivate_divide(cl_device_id d) {
    cl_device_fp_config config = 0;
    return clGetDeviceInfo(d, CL_DEVICE_SINGLE_FP_CONFIG, sizeof config, &config, 0) == CL_SUCCESS
        && (config & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) != 0;
}

/* Whether a card's OpenCL names `cl_khr_integer_dot_product`: its four-byte dot for `dot4` (▶ the generator's DOT4_DEFINITION). */
static inline bool khronos_opencl1_base__zzprivate_integer_dot(cl_device_id d) {
    char list[8192] = "";
    return clGetDeviceInfo(d, CL_DEVICE_EXTENSIONS, sizeof list - 1u, list, 0) == CL_SUCCESS
        && khronos_opencl1_base__zzprivate_extension(list, "cl_khr_integer_dot_product");
}
/* Why a build of `p` failed, on stderr: the compiler's code and its log. */
static inline void khronos_opencl1_base__zzprivate_say_build(cl_program scores, cl_device_id device, cl_int code, const char* options) {
    size_t n = 0u;
    (void)clGetProgramBuildInfo(scores, device, CL_PROGRAM_BUILD_LOG, 0, 0, &n);
    char* log = (char*)malloc(n + 1u);
    if (log) {
        (void)clGetProgramBuildInfo(scores, device, CL_PROGRAM_BUILD_LOG, n, log, 0);
        log[n] = 0;
    }
    fprintf(stderr, KHRONOS_OPENCL1_BASE__NAME ": nn's kernels did not build (OpenCL error %d, options \"%s\"):\n%s\n", (int)code,
            options, log ? log : "");
    free(log);
}

/* A card's program, built once, under the lock — at the card's first bind (▶ sys.cuh, `sys__device__bind`), which refuses a
 * card it does not build for. A build that fails says why on stderr, once; with the family's option for large buffers
 * it is tried again without it, the card then holding no buffer past its largest. */
static inline bool khronos_opencl1_base__zzprivate_program_up(khronos_opencl1_base__state* s, uint32_t card) {
    if (khronos_opencl1_base__zzprivate_program[card]) return true;
    if (khronos_opencl1_base__zzprivate_tried[card]) return false;
    khronos_opencl1_base__zzprivate_tried[card] = true;
    const char* text = khronos_opencl1_base__kernel_source;
    cl_int err = CL_SUCCESS;
    cl_program p = clCreateProgramWithSource(s->context[card], 1u, &text, 0, &err);
    if (err != CL_SUCCESS) return false;
    const bool read_only = khronos_opencl1_base__zzprivate_read_only(s->device[card]);
    const char* dp4a = khronos_opencl1_base__zzprivate_dp4a(s->device[card]) ? " -D KHRONOS_OPENCL1_BASE__DP4A"
                     : khronos_opencl1_base__zzprivate_integer_dot(s->device[card]) ? " -D KHRONOS_OPENCL1_BASE__INTEGER_DOT" : "";
    const bool sub_groups = !khronos_opencl1_base__zzprivate_sub_groups_refused[card] && khronos_opencl1_base__zzprivate_sub_groups(s->device[card]);
    const char* divide = khronos_opencl1_base__zzprivate_divide(s->device[card]) ? " -cl-fp32-correctly-rounded-divide-sqrt" : "";
    const bool xmx = !khronos_opencl1_base__zzprivate_xmx_refused[card] && khronos_opencl1_base__zzprivate_xmx(s->device[card]);
    const char* block2d = xmx && khronos_opencl1_base__zzprivate_block2d(s->device[card]) ? " -D KHRONOS_OPENCL1_BASE__BLOCK2D" : "";
    const char* registers = "";
    char options[512], small[512];
    snprintf(options, sizeof options, "%s%s%s%s%s%s%s%s%s", read_only ? "-cl-std=CL1.2 -D KHRONOS_OPENCL1_BASE__READ_ONLY" : "-cl-std=CL1.2", divide, dp4a,
             sub_groups ? " -D KHRONOS_OPENCL1_BASE__SUB_GROUPS" : "", xmx ? " -D KHRONOS_OPENCL1_BASE__XMX" : "", block2d, registers,
             KHRONOS_OPENCL1_BASE__BUILD_OPTIONS, KHRONOS_OPENCL1_BASE__BUILD_OPTIONS_LARGE);
    snprintf(small, sizeof small, "%s%s%s%s%s%s%s%s", read_only ? "-cl-std=CL1.2 -D KHRONOS_OPENCL1_BASE__READ_ONLY" : "-cl-std=CL1.2", divide, dp4a,
             sub_groups ? " -D KHRONOS_OPENCL1_BASE__SUB_GROUPS" : "", xmx ? " -D KHRONOS_OPENCL1_BASE__XMX" : "", block2d, registers,
             KHRONOS_OPENCL1_BASE__BUILD_OPTIONS);
    cl_int built_code = clBuildProgram(p, 1u, &s->device[card], options, 0, 0);
    /* ⛳ TWO FALLBACKS, EACH ITS OWN: a compiler refusing the program is asked again without the matrix engines' kernels (the
     *   sub-groups kept), then — still refusing — with the matrix engines alone (the sub-groups dropped), then with neither;
     *   so a compiler that refuses either one keeps the other */
    if (built_code != CL_SUCCESS && (xmx || sub_groups)) {
        khronos_opencl1_base__zzprivate_say_build(p, s->device[card], built_code, options);
        (void)clReleaseProgram(p);
        if (xmx && sub_groups) {
            khronos_opencl1_base__zzprivate_xmx_refused[card] = true;
            fprintf(stderr, KHRONOS_OPENCL1_BASE__NAME ": built again without the matrix engines' kernels\n");
        } else if (sub_groups && !khronos_opencl1_base__zzprivate_xmx_alone_tried[card] && khronos_opencl1_base__zzprivate_xmx(s->device[card])) {
            khronos_opencl1_base__zzprivate_sub_groups_refused[card] = true;
            khronos_opencl1_base__zzprivate_xmx_refused[card] = false;
            khronos_opencl1_base__zzprivate_xmx_alone_tried[card] = true;
            fprintf(stderr, KHRONOS_OPENCL1_BASE__NAME ": built again with the matrix engines' kernels and without the sub-groups' kernels\n");
        } else if (xmx) {
            khronos_opencl1_base__zzprivate_xmx_refused[card] = true;
            fprintf(stderr, KHRONOS_OPENCL1_BASE__NAME ": built again without the matrix engines' kernels\n");
        } else {
            khronos_opencl1_base__zzprivate_sub_groups_refused[card] = true;
            fprintf(stderr, KHRONOS_OPENCL1_BASE__NAME ": built again without the sub-groups' kernels\n");
        }
        khronos_opencl1_base__zzprivate_tried[card] = false;
        return khronos_opencl1_base__zzprivate_program_up(s, card);
    }
    if (built_code != CL_SUCCESS) {
        khronos_opencl1_base__zzprivate_say_build(p, s->device[card], built_code, options);
        if (KHRONOS_OPENCL1_BASE__BUILD_OPTIONS_LARGE[0] == 0) { (void)clReleaseProgram(p); return false; }
        built_code = clBuildProgram(p, 1u, &s->device[card], small, 0, 0);
        if (built_code != CL_SUCCESS) {
            khronos_opencl1_base__zzprivate_say_build(p, s->device[card], built_code, small);
            (void)clReleaseProgram(p);
            return false;
        }
        s->small_only[card] = true;
        fprintf(stderr, KHRONOS_OPENCL1_BASE__NAME ": built without \"%s\" — no buffer past this card's largest, %llu bytes\n",
                KHRONOS_OPENCL1_BASE__BUILD_OPTIONS_LARGE, (unsigned long long)s->largest[card]);
    }
    /* ⛳ A COMPILER MAY BUILD A PROGRAM AND LEAVE KERNELS OUT OF IT, saying nothing (Intel's, ▶
     *   `scripts/opencl1_kernel_source.py`'s `INLINE`): said here, once, so a door that does not launch has its reason */
    cl_uint built = 0u;
    if (clGetProgramInfo(p, CL_PROGRAM_NUM_KERNELS, sizeof built, &built, 0) == CL_SUCCESS && built < khronos_opencl1_base__kernel_count)
        fprintf(stderr, KHRONOS_OPENCL1_BASE__NAME ": the card's compiler built %u of the program's %u kernels\n", (unsigned)built,
                khronos_opencl1_base__kernel_count);
    khronos_opencl1_base__zzprivate_kernels[card] =
        (khronos_opencl1_base__kernel*)calloc(khronos_opencl1_base__kernel_count, sizeof(khronos_opencl1_base__kernel));
    if (khronos_opencl1_base__zzprivate_kernels[card] == 0) { (void)clReleaseProgram(p); return false; }
    khronos_opencl1_base__zzprivate_program[card] = p;
    snprintf(khronos_opencl1_base__zzprivate_options[card], sizeof khronos_opencl1_base__zzprivate_options[card], "%s", s->small_only[card] ? small : options);
    khronos_opencl1_base__zzprivate_xmx_built[card] = xmx;
    khronos_opencl1_base__zzprivate_block2d_built[card] = block2d[0] != 0;
    return true;
}

/* Whether the card's compiler builds this family's program: what `sys__device__bind` asks, under the lock, once a card. */
static bool khronos_opencl1_base__zzpackage_card_builds(khronos_opencl1_base__state* s, uint32_t card) {
    return khronos_opencl1_base__zzprivate_program_up(s, card);
}
/* Whether the bound card's program holds the matrix engines' kernels (▶ `khronos_opencl1_base__zzprivate_xmx`): the A GEMM's
 * doors launch them there, and their own GEMM elsewhere. */
static bool khronos_opencl1_base__zzpackage_xmx(void) {
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    return card < KHRONOS_OPENCL1_BASE__DEVICES_MAX && khronos_opencl1_base__zzprivate_xmx_built[card];
}

/* Whether the bound card's program was built with Intel's 2D block reads as well as the matrix engines' kernels. */
static bool khronos_opencl1_base__zzpackage_block2d(void) {
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    return card < KHRONOS_OPENCL1_BASE__DEVICES_MAX && khronos_opencl1_base__zzprivate_xmx_built[card] && khronos_opencl1_base__zzprivate_block2d_built[card];
}

/* Whether the family builds kernel `name` in the large register program (▶ above). */
static inline bool khronos_opencl1_base__zzprivate_large_register(const char* name) {
    for (uint32_t i = 0u; khronos_opencl1_base__large_register_kernels[i]; ++i)
        if (strcmp(khronos_opencl1_base__large_register_kernels[i], name) == 0) return true;
    return false;
}
/* The large register program on `card`, built once on first use; null where the family has no such option or the compiler refused it. */
static inline cl_program khronos_opencl1_base__zzprivate_program_large_up(khronos_opencl1_base__state* s, uint32_t card) {
#ifdef KHRONOS_OPENCL1_BASE__LARGE_REGISTERS
    if (khronos_opencl1_base__zzprivate_program_large[card]) return khronos_opencl1_base__zzprivate_program_large[card];
    if (khronos_opencl1_base__zzprivate_large_tried[card]) return 0;
    khronos_opencl1_base__zzprivate_large_tried[card] = true;
    const char* text = khronos_opencl1_base__kernel_source;
    cl_int err = CL_SUCCESS;
    cl_program p = clCreateProgramWithSource(s->context[card], 1u, &text, 0, &err);
    if (err != CL_SUCCESS) return 0;
    char options[640];
    snprintf(options, sizeof options, "%s%s", khronos_opencl1_base__zzprivate_options[card], KHRONOS_OPENCL1_BASE__LARGE_REGISTERS);
    const cl_int built = clBuildProgram(p, 1u, &s->device[card], options, 0, 0);
    if (built != CL_SUCCESS) {
        khronos_opencl1_base__zzprivate_say_build(p, s->device[card], built, options);
        fprintf(stderr, KHRONOS_OPENCL1_BASE__NAME ": the large register file refused — those kernels from the program as built\n");
        (void)clReleaseProgram(p);
        return 0;
    }
    khronos_opencl1_base__zzprivate_program_large[card] = p;
    return p;
#else
    (void)s; (void)card;
    return 0;
#endif
}

/* The kernel called `name` on `card`, made on first use; a kernel the program does not have is remembered
 * too, as a null one. */
static inline khronos_opencl1_base__kernel* khronos_opencl1_base__zzprivate_kernel(khronos_opencl1_base__state* s, uint32_t card, const char* name) {
    uint32_t* count = &khronos_opencl1_base__zzprivate_kernel_count[card];
    if (!khronos_opencl1_base__zzprivate_program_up(s, card)) return 0;
    khronos_opencl1_base__kernel* ks = khronos_opencl1_base__zzprivate_kernels[card];
    for (uint32_t i = 0u; i < *count; ++i)
        if (strcmp(ks[i].name, name) == 0) return ks[i].kernel ? &ks[i] : 0;
    if (*count == khronos_opencl1_base__kernel_count) return 0;
    cl_int err = CL_SUCCESS;
    cl_program from = khronos_opencl1_base__zzprivate_program[card];
    if (khronos_opencl1_base__zzprivate_large_register(name)) {
        const cl_program large = khronos_opencl1_base__zzprivate_program_large_up(s, card);
        if (large) from = large;
    }
    cl_kernel k = clCreateKernel(from, name, &err);
    if (err != CL_SUCCESS) k = 0;
    cl_uint args = 0u;
    if (k && clGetKernelInfo(k, CL_KERNEL_NUM_ARGS, sizeof args, &args, 0) != CL_SUCCESS) { (void)clReleaseKernel(k); k = 0; }
    ks[*count].name = name; ks[*count].kernel = k; ks[*count].generation = ~0ull; ks[*count].args = args;
    return k ? &ks[(*count)++] : (++*count, (khronos_opencl1_base__kernel*)0);
}

/* ⭐ ONE RESIDENT WAVE OF A KERNEL: how many of its work-groups of `lanes` lanes, in sub-groups of `sub_group`, the bound card
 *   holds at once — its Xe-cores (`cl_intel_device_attribute_query`: slices × sub-slices a slice, into `units`), times the groups
 *   an Xe-core holds by its hardware threads (EUs × threads an EU, fewer where the kernel's registers lower its largest
 *   work-group below the device's) and by its shared memory (the device's over the kernel's). 0 where the card does not say: its
 *   caller launches a work-group a tile. Asked once a card and kernel. */
#define KHRONOS_OPENCL1_BASE__ZZPRIVATE_RESIDENT_KERNELS 8u
static uint32_t khronos_opencl1_base__zzpackage_resident_groups(const char* name, uint32_t lanes, uint32_t sub_group, uint32_t* units) {
    static const char* names[KHRONOS_OPENCL1_BASE__DEVICES_MAX][KHRONOS_OPENCL1_BASE__ZZPRIVATE_RESIDENT_KERNELS];
    static uint32_t groups[KHRONOS_OPENCL1_BASE__DEVICES_MAX][KHRONOS_OPENCL1_BASE__ZZPRIVATE_RESIDENT_KERNELS];
    static uint32_t cores[KHRONOS_OPENCL1_BASE__DEVICES_MAX];
    *units = 0u;
    khronos_opencl1_base__state* s = khronos_opencl1_base__zzpackage_up();
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    if (s == 0 || card >= s->count || card >= KHRONOS_OPENCL1_BASE__DEVICES_MAX || lanes == 0u || sub_group == 0u || lanes % sub_group != 0u) return 0u;
    uint32_t wave = 0u;
    sys_os__lock__take(&khronos_opencl1_base__zzpackage_lock);
    uint32_t slot = 0u;
    while (slot < KHRONOS_OPENCL1_BASE__ZZPRIVATE_RESIDENT_KERNELS && names[card][slot] != 0 && strcmp(names[card][slot], name) != 0) ++slot;
    if (slot < KHRONOS_OPENCL1_BASE__ZZPRIVATE_RESIDENT_KERNELS && names[card][slot] != 0) { wave = groups[card][slot]; *units = cores[card]; }
    else {
        khronos_opencl1_base__kernel* k = khronos_opencl1_base__zzprivate_kernel(s, card, name);
        cl_uint slices = 0u, sub_slices = 0u, eus = 0u, threads = 0u;
        size_t kernel_most = 0u, device_most = 0u;
        cl_ulong kernel_local = 0u, device_local = 0u;
        const cl_device_id d = s->device[card];
        const bool said = k != 0
            && clGetDeviceInfo(d, 0x4252 /* CL_DEVICE_NUM_SLICES_INTEL */, sizeof slices, &slices, 0) == CL_SUCCESS
            && clGetDeviceInfo(d, 0x4253 /* CL_DEVICE_NUM_SUB_SLICES_PER_SLICE_INTEL */, sizeof sub_slices, &sub_slices, 0) == CL_SUCCESS
            && clGetDeviceInfo(d, 0x4254 /* CL_DEVICE_NUM_EUS_PER_SUB_SLICE_INTEL */, sizeof eus, &eus, 0) == CL_SUCCESS
            && clGetDeviceInfo(d, 0x4255 /* CL_DEVICE_NUM_THREADS_PER_EU_INTEL */, sizeof threads, &threads, 0) == CL_SUCCESS
            && clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof device_most, &device_most, 0) == CL_SUCCESS
            && clGetDeviceInfo(d, CL_DEVICE_LOCAL_MEM_SIZE, sizeof device_local, &device_local, 0) == CL_SUCCESS
            && clGetKernelWorkGroupInfo(k->kernel, d, CL_KERNEL_WORK_GROUP_SIZE, sizeof kernel_most, &kernel_most, 0) == CL_SUCCESS
            && clGetKernelWorkGroupInfo(k->kernel, d, CL_KERNEL_LOCAL_MEM_SIZE, sizeof kernel_local, &kernel_local, 0) == CL_SUCCESS;
        if (said && slices != 0u && sub_slices != 0u && eus != 0u && threads != 0u && kernel_most >= lanes) {
            uint64_t unit_threads = (uint64_t)eus * threads;
            if (kernel_most < device_most && kernel_most / sub_group < unit_threads) unit_threads = kernel_most / sub_group;
            uint64_t per_unit = unit_threads / (lanes / sub_group);
            if (kernel_local != 0u && device_local / kernel_local < per_unit) per_unit = device_local / kernel_local;
            if (per_unit == 0u) per_unit = 1u;
            const uint64_t all = (uint64_t)slices * sub_slices * per_unit;
            wave = all < 0xFFFFFFFFull ? (uint32_t)all : 0xFFFFFFFFu;
            cores[card] = slices * sub_slices;
            *units = cores[card];
        }
        if (slot < KHRONOS_OPENCL1_BASE__ZZPRIVATE_RESIDENT_KERNELS) { names[card][slot] = name; groups[card][slot] = wave; }
    }
    sys_os__lock__give(&khronos_opencl1_base__zzpackage_lock);
    return wave;
}


/* Start the kernel called `name` on `blocks` blocks of `threads` threads. `kernel` is null: this family
 * compiles no kernel of its own, so there is no address to take.
 * ⛳ UNDER THE LOCK, because a kernel's arguments belong to the kernel object and not to the launch: two
 *   threads setting them at once would launch each other's. */
static inline void nn_khronos_opencl1_base__silicon__launch(const void* kernel, const char* name, uint32_t blocks, uint32_t threads,
                                       void** args, const size_t* sizes, uint32_t count) {
    (void)kernel;
    khronos_opencl1_base__state* s = khronos_opencl1_base__zzpackage_up();
    cl_command_queue q = khronos_opencl1_base__zzpackage_queue();
    if (s == 0 || q == 0) return;
    sys_os__lock__take(&khronos_opencl1_base__zzpackage_lock);
    const uint32_t card = sys_khronos_opencl1_base__device__bound();
    khronos_opencl1_base__kernel* k = card < s->count ? khronos_opencl1_base__zzprivate_kernel(s, card, name) : 0;
    bool ok = k != 0;
    for (uint32_t i = 0u; ok && i < count; ++i) ok = clSetKernelArg(k->kernel, i, sizes[i], args[i]) == CL_SUCCESS;
    if (ok && k->generation != s->generation[card]) {
        /* every argument past the door's an arena: one set, or two on a read-only kernel of a card that takes them */
        for (uint32_t i = count; ok && i < k->args; ++i)
            ok = clSetKernelArg(k->kernel, i, sizeof(cl_mem), &s->arena[card][(i - count) % KHRONOS_OPENCL1_BASE__ARENAS].buffer) == CL_SUCCESS;
        if (ok) k->generation = s->generation[card];
    }
    if (ok) ok = khronos_opencl1_base__zzpackage_launching(s, q, args, sizes, count);
    if (ok) {
        const size_t global = (size_t)blocks * (size_t)threads, local = (size_t)threads;
        cl_event* ev = 0;
        ok = clEnqueueNDRangeKernel(q, k->kernel, 1u, 0, &global, &local, 0u, 0, ev) == CL_SUCCESS;
        khronos_opencl1_base__zzpackage_queued = 1u;   /* the calling verb returns before the card has run it (▶ sys.cuh) */
    }
    sys_os__lock__give(&khronos_opencl1_base__zzpackage_lock);
    if (!ok) {
        fprintf(stderr, KHRONOS_OPENCL1_BASE__NAME ": %s did not launch\n", name);
        khronos_opencl1_base__zzpackage_launch_refused(card);
    }
}
#define NN__SILICON__LAUNCH__ANSWER nn_khronos_opencl1_base__silicon__launch

/* ⛳ ON THE CARD THE PRIMITIVES ARE THE KERNELS' OWN, written into their source by the build: OpenCL's `exp`, `sqrt`,
 *   `log`, `cos` and `sin`, the precise ones; `get_local_id(0)`, `get_local_size(0)`, `get_group_id(0)` and
 *   `get_num_groups(0)`; a fold through the block's shared memory; `vload_half`. On the host side of this binary — a door's host body, where
 *   the card's compiler did not build its kernel — a body is one lane of one, and nn's base answers it; the GEMM's tile
 *   alone is this family's here, the card's, so the host body runs the loops its kernel runs. */
static __device__ inline float khronos_opencl1_base__zzpackage_lanes_sum_each(float part, uint32_t width) { (void)width; return part; }
static __device__ inline float khronos_opencl1_base__zzpackage_run16_sum(float part) { return part; }
static __device__ inline void khronos_opencl1_base__zzpackage_i16_stage(const uint16_t* x, uint32_t columns, const int16_t* table, uint32_t mode) {
    (void)x; (void)columns; (void)table; (void)mode;          /* the card's alone */
}
static __device__ inline void khronos_opencl1_base__zzpackage_i16_rows(float* parts, const uint8_t* codes, uint32_t row_bytes, uint32_t r0, uint32_t rows,
                                                                    uint32_t R, uint32_t mode) {
    (void)codes; (void)row_bytes; (void)r0; (void)rows; (void)mode; for (uint32_t k = 0u; k < R; ++k) parts[k] = 0.0f;
}
static __device__ inline float khronos_opencl1_base__zzpackage_run8_sum(float part) { return part; }
static __device__ inline float khronos_opencl1_base__zzpackage_dot_halves_alone(const uint16_t* a, const uint16_t* b, uint32_t length) {
    (void)a; (void)b; (void)length; return 0.0f;      /* the card's alone: no host body reaches it */
}
static __device__ inline void khronos_opencl1_base__zzpackage_levels_stage(const float* table) { (void)table; }
static __device__ inline float khronos_opencl1_base__zzpackage_level4(const float* table, uint32_t e) { return table[256u + e]; }
static __device__ inline float khronos_opencl1_base__zzpackage_level8(const float* table, uint32_t e) { return table[e]; }
static __device__ inline void khronos_opencl1_base__zzpackage_a_pairs_stage(const uint16_t* pairs) { (void)pairs; }
static __device__ inline uint32_t khronos_opencl1_base__zzpackage_a_pair(const uint16_t* pairs, uint32_t b) { return (uint32_t)pairs[b]; }
static __device__ inline void khronos_opencl1_base__zzpackage_a_products_stage(const uint16_t* pairs) { (void)pairs; }
static __device__ inline int32_t khronos_opencl1_base__zzpackage_a_product(uint32_t c, uint32_t v) { (void)c; (void)v; return 0; }
static __device__ inline void khronos_opencl1_base__zzpackage_pairs_stage(const uint16_t* pairs) { (void)pairs; }
static __device__ inline void khronos_opencl1_base__zzpackage_words_stage(const uint16_t* words) { (void)words; }
static __device__ inline float khronos_opencl1_base__zzpackage_lanes_hadamard(float vector, uint32_t width) { (void)width; return vector; }
/* NN-272's A (▶ overrides/kernels.cuh): the integer fold, four byte products, and A's two float steps, nn's expressions. */
static __device__ inline int32_t nn_base__expert__int8_vector_quantise(uint16_t value, float inverse);   /* nn's, below */
static __device__ inline float nn_base__silicon__half_to_float(uint16_t h);                         /* nn's, below */
static __device__ inline int32_t khronos_opencl1_base__zzpackage_lanes_sum_each_int(int32_t part, uint32_t width) { (void)width; return part; }
static __device__ inline void khronos_opencl1_base__zzpackage_sub_groups_sum8_int(int32_t* sums) { (void)sums; }
static __device__ inline int32_t khronos_opencl1_base__zzpackage_dot4(uint32_t a, uint32_t b, int32_t c) {
    return c + (int32_t)(int8_t)(a & 0xFFu) * (int32_t)(int8_t)(b & 0xFFu) + (int32_t)(int8_t)((a >> 8) & 0xFFu) * (int32_t)(int8_t)((b >> 8) & 0xFFu)
             + (int32_t)(int8_t)((a >> 16) & 0xFFu) * (int32_t)(int8_t)((b >> 16) & 0xFFu) + (int32_t)(int8_t)(a >> 24) * (int32_t)(int8_t)(b >> 24);
}
/* A sub-group's products on the matrix engines: the card's alone, its kernels launched only on a card built with them. */
static __device__ inline void khronos_opencl1_base__zzpackage_xmx_tiled(float* sums, const uint8_t* b, uint32_t row_bytes, uint32_t b_rows, uint32_t r0,
                                                                     const uint16_t* a, const uint32_t* rows, uint32_t first, uint32_t count,
                                                                     uint32_t inner, uint32_t codes, uint32_t sp, const uint16_t* levels) {
    (void)b; (void)row_bytes; (void)b_rows; (void)r0; (void)a; (void)rows; (void)first; (void)count; (void)inner; (void)codes; (void)sp; (void)levels;
    for (uint32_t k = 0u; k < 64u; ++k) sums[k] = 0.0f;        /* the card's alone: no door launches it on the host */
}
static __device__ inline void khronos_opencl1_base__zzpackage_xmx_wg(float* sums, const uint8_t* b, uint32_t row_bytes, uint32_t b_rows, uint32_t r0,
                                                                 const uint16_t* a, uint32_t first, uint32_t count, uint32_t rows_all, uint32_t inner,
                                                                 uint32_t codes, const uint16_t* levels) {
    (void)b; (void)row_bytes; (void)b_rows; (void)r0; (void)a; (void)first; (void)count; (void)rows_all; (void)inner; (void)codes; (void)levels;
    for (uint32_t k = 0u; k < 64u; ++k) sums[k] = 0.0f;        /* the card's alone: no door launches it on the host */
}
static __device__ inline void khronos_opencl1_base__zzpackage_xmx_fast_rows(float* sums, const uint8_t* row, const uint16_t* a, const uint32_t* rows,
                                                                            const uint16_t* levels, uint32_t first, uint32_t count, uint32_t inner,
                                                                            uint32_t codes, uint32_t real, uint32_t block) {
    (void)row; (void)a; (void)rows; (void)levels; (void)first; (void)count; (void)inner; (void)codes; (void)real; (void)block;
    for (uint32_t k = 0u; k < 32u; ++k) sums[k] = 0.0f;
}
static __device__ inline void khronos_opencl1_base__zzpackage_xmx_fast_wide(float* sums, const uint8_t* row, const uint16_t* a, const uint16_t* levels,
                                                                            uint32_t first, uint32_t count, uint32_t inner, uint32_t codes, uint32_t real,
                                                                            uint32_t block) {
    (void)row; (void)a; (void)levels; (void)first; (void)count; (void)inner; (void)codes; (void)real; (void)block;
    for (uint32_t k = 0u; k < 64u; ++k) sums[k] = 0.0f;
}
static __device__ inline void khronos_opencl1_base__zzpackage_xmx_fast_split(float* sums, const uint8_t* row, const uint16_t* a, const uint32_t* rows,
                                                                             const uint16_t* levels, uint32_t first, uint32_t count, uint32_t inner,
                                                                             uint32_t codes, uint32_t real, uint32_t block, uint32_t mt) {
    (void)row; (void)a; (void)rows; (void)levels; (void)first; (void)count; (void)inner; (void)codes; (void)real; (void)block; (void)mt;
    for (uint32_t k = 0u; k < 32u; ++k) sums[k] = 0.0f;
}
static __device__ inline int32_t khronos_opencl1_base__zzpackage_i8_row_dot(const uint8_t* row, const uint8_t* x, uint32_t columns) {
    (void)row; (void)x; (void)columns;
    return 0;                                                       /* the card's alone: no door launches it on the host */
}
static __device__ inline void khronos_opencl1_base__zzpackage_xmx_i8_regs4(int32_t* sums, const uint8_t* x, const uint8_t* codes, uint32_t count, uint32_t rows,
                                                                        uint32_t columns, uint32_t p0, uint32_t r0, const uint16_t* pairs) {
    (void)x; (void)codes; (void)count; (void)rows; (void)columns; (void)p0; (void)r0; (void)pairs;
    for (uint32_t k = 0u; k < 128u; ++k) sums[k] = 0;            /* the card's alone: no door launches it on the host */
}
static __device__ inline void khronos_opencl1_base__zzpackage_xmx_i8_regs(int32_t* sums, const uint8_t* x, const uint8_t* w, uint32_t count, uint32_t rows,
                                                                       uint32_t columns, uint32_t p0, uint32_t r0) {
    (void)x; (void)w; (void)count; (void)rows; (void)columns; (void)p0; (void)r0;
    for (uint32_t k = 0u; k < 128u; ++k) sums[k] = 0;            /* the card's alone: no door launches it on the host */
}
static __device__ inline void khronos_opencl1_base__zzpackage_xmx_i8_tiled(int32_t* sums, const uint8_t* b, uint32_t row_bytes, uint32_t b_rows,
                                                                        uint32_t r0, const uint8_t* q, uint32_t count, uint32_t columns, uint32_t sp,
                                                                        const uint16_t* pairs) {
    (void)b; (void)row_bytes; (void)b_rows; (void)r0; (void)q; (void)count; (void)columns; (void)sp; (void)pairs;
    for (uint32_t k = 0u; k < 64u; ++k) sums[k] = 0;            /* the card's alone: no door launches it on the host */
}
static __device__ inline void khronos_opencl1_base__zzpackage_xmx_rows(int32_t* sums, const uint8_t* row, const uint8_t* q, const uint16_t* pairs, uint32_t columns,
                                                                       uint32_t count, uint32_t first, uint32_t last, uint32_t real) {
    (void)row; (void)q; (void)pairs; (void)columns; (void)count; (void)first; (void)last; (void)real;
    for (uint32_t k = 0u; k < 32u; ++k) sums[k] = 0;
}
static __device__ inline uint32_t khronos_opencl1_base__zzpackage_a_quantise(uint16_t h, float inverse) {
    return (uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise(h, inverse);
}
static __device__ inline float khronos_opencl1_base__zzpackage_a_value(int32_t sum, float c, uint16_t scale, float third) {
    const float k = (c * nn_base__silicon__half_to_float(scale)) * third;
    return (float)sum * k;
}
/* A float as the half an answer holds, in the low 16 bits, and bit 16 set where it overflowed a half: nn's conversion's bits and
 *   fault. On the card the card's own conversion, selected to give nn's bits (▶ the generator's `half_bits`); here nn's. */
static __device__ inline uint16_t nn_base__half__from_float(float f, unsigned int* over);   /* nn's, below */
static __device__ inline uint32_t khronos_opencl1_base__zzpackage_half_bits(float f) {
    unsigned int over = 0u;
    const uint16_t h = nn_base__half__from_float(f, &over);
    return (uint32_t)h | (over != 0u ? 0x10000u : 0u);
}
/* …the card's own conversion alone, where a kernel's own test answers nn's NaNs (the float tile's: ▶ overrides/kernels.cuh's
 *   `fast_tile_wg`); here nn's */
static __device__ inline uint16_t khronos_opencl1_base__zzpackage_half_card(float f) {
    unsigned int over = 0u;
    return nn_base__half__from_float(f, &over);
}
/* 1 where any of the eight `sums[m] · scale` is finite and rounds past a half's largest — nn's overflow — else 0; on the card
 *   one compare of the eight at once (▶ the generator's `overflow8`) */
static __device__ inline uint32_t khronos_opencl1_base__zzpackage_overflow8(const float* sums, float scale) {
    uint32_t over = 0u;
    for (uint32_t m = 0u; m < 8u; ++m) over |= khronos_opencl1_base__zzpackage_half_bits(sums[m] * scale) >> 16;
    return over;
}
static __device__ inline nn__gemm_tile nn_khronos_opencl1_base__silicon__gemm_tile(void) { nn__gemm_tile t = {1u, 4u}; return t; }
#define NN__SILICON__GEMM_TILE__ANSWER nn_khronos_opencl1_base__silicon__gemm_tile

#endif /* SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_NN_CUH */
