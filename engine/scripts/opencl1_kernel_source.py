#!/usr/bin/env python3
"""opencl1_kernel_source.py — every package's kernels as one OpenCL C 1.2 program, for the OpenCL 1.2 families
(`khronos_opencl1_base`: `nvidia_opencl1`, `intel_opencl1_igpu`).

    python3 scripts/opencl1_kernel_source.py <out.c>

OpenCL C 1.2 has no generic address space: every pointer says where what it points at lives — `__global`
(the card's memory), `__constant`, `__local` (a block's shared memory) or `__private` (a lane's own, which
an unqualified pointer means). nn's bodies are written once for every family, with plain pointers, and
OpenCL C 2.0 takes them as generic ones. So this writes the 1.2 program from the same flattened source as
`opencl_kernel_source.py` and works out each pointer's space, rather than nn's source naming one:

  1. PARSE the flattened card side (pycparser, `scripts/third_party/`), with one plain C function per door
     row standing in for its kernel.
  2. INFER, from the kernels down: a kernel's pointer arguments are the card's memory; an array declared in
     a body is the lane's own; a table at the program's top is `__constant`. Each pointer the program
     declares — a parameter, a local, a return, a cast — is unified with every pointer that flows into it
     (an initialiser, an assignment, an argument, a return). Two spaces meeting in one pointer stop the
     build with the function's name: one function would need a copy for each.
  3. AN ADDRESS IS AN ARENA AND AN OFFSET. A 1.2 card has no shared virtual memory, so the family hands
     out addresses inside a few large buffers (`khronos_opencl1_base/sys.cuh`) and every kernel is given those
     buffers. Wherever the program turns a number into a pointer — a kernel's argument, an address a table
     carries — it becomes the buffer's pointer plus the offset.
  4. THE FOLDS through the block's shared memory: `nn__silicon__lanes_sum` and its kin take a `__local`
     scratch the kernel declares, handed down to every function that reaches one.
  4b. THE READ-ONLY ARENAS: a kernel the family names in its `READ_ONLY_ROWS` reads through its pointers to `const`
     only memory no lane writes while it runs, so each address it turns into such a pointer is taken from the arenas
     handed to it a second time, `const restrict`, chosen by a switch — on a card built with `<FAMILY>__READ_ONLY`
     (▶ the family's `nn.cuh`). A compiler then knows each read for what it is: NVIDIA's reads it through the lanes'
     read-only cache, the one a Pascal card keeps a read of its memory in. Without the macro the second set is the
     first, and the read is the arena's.
  5. WRITE the program, and check it with an OpenCL C 1.2 compiler when one is on the machine (ROCm's clang, as the
     2.0 generator does).

`OPENCL1_PROGRAM=<file>` also writes the program as plain OpenCL C, to read or to hand a compiler.
"""
import os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'third_party'))
sys.path.insert(0, HERE)
from pycparser import c_ast, c_generator, c_parser   # noqa: E402
import opencl_kernel_source as two                      # noqa: E402  the 2.0 generator: the flatten and the door rows

FAMILY = 'khronos_opencl1_base'   # the source the 1.2 families are built from: the program's names
ARENAS = 32            # buffers a kernel is handed; the family's `KHRONOS_OPENCL1_BASE__ARENAS`
LANES_MAX = 256        # nn's `NN__SILICON__LANES_MAX`: the fold's scratch, one float a lane
AT = FAMILY + '__zzprivate_at'
RO_AT = FAMILY + '__zzprivate_ro_at'
READ_ONLY = FAMILY.upper() + '__READ_ONLY'   # the macro a card's build defines to hand its kernels the read-only arenas
SUB_GROUPS = FAMILY.upper() + '__SUB_GROUPS'  # the macro a card's build defines where its OpenCL has Intel's sub-groups
INLINE = FAMILY.upper() + '__INLINE'         # what every function of the program is written with: nothing, or what a family's build defines
# the family's own kernels, read after nn's card side: the doors it runs faster than nn's generic body launch them by name
OVERRIDES = os.path.join(HERE, '..', 'src', 'silicon_families', FAMILY, 'overrides', 'kernels.cuh')
G, C, P = '__global', '__constant', '__private'

# the names a parser needs that OpenCL C has built in; parsed, never written
PARSE_ONLY = ('typedef unsigned long ulong; typedef unsigned int uint; typedef unsigned short ushort;\n'
              'typedef unsigned char uchar; typedef _Bool bool; typedef unsigned short half;\n')
# ⛳ `SYS__NOINLINE` RIDES THROUGH THE PARSER AS `_Noreturn`, the one function specifier it keeps that nn's card side never
#   uses, and is written back as the attribute
SPELLINGS = ('#define constexpr const\n#define static_assert _Static_assert\n'
             '#define alignas(n) __attribute__((aligned(n)))\n#define alignof(t) _Alignof(t)\n'
             '#define __device__\n#define SYS__NOINLINE _Noreturn\n')
# ⛳ THE FAMILY'S ANSWERS ARE `nn_khronos_opencl1_base__silicon__<p>`, named to nn's doors by `NN__SILICON__<P>__ANSWER` before
#   nn's `gpu/silicon.cuh` is read, so the bodies reach the parser calling them; the kernels this writes call them too.
PRIMITIVES = ('expf', 'sqrtf', 'logf', 'cosf', 'sinf', 'lane', 'lanes', 'block', 'blocks', 'lanes_sum', 'lanes_max',
              'lanes_sums', 'lanes_trees', 'half_to_float', 'dot2', 'gemm_tile')
ANSWERS = ''.join('#define NN__SILICON__%s__ANSWER nn_khronos_opencl1_base__silicon__%s\n' % (p.upper(), p) for p in PRIMITIVES)
FIRST = two.FIRST.replace('nn__silicon__', 'nn_khronos_opencl1_base__silicon__')
# what the bodies call of the family, as the parser sees it; the definitions are written in their place
SILICON = {
    'nn_khronos_opencl1_base__silicon__expf':  'float nn_khronos_opencl1_base__silicon__expf(float x);',
    'nn_khronos_opencl1_base__silicon__sqrtf': 'float nn_khronos_opencl1_base__silicon__sqrtf(float x);',
    'nn_khronos_opencl1_base__silicon__logf':  'float nn_khronos_opencl1_base__silicon__logf(float x);',
    'nn_khronos_opencl1_base__silicon__cosf':  'float nn_khronos_opencl1_base__silicon__cosf(float x);',
    'nn_khronos_opencl1_base__silicon__sinf':  'float nn_khronos_opencl1_base__silicon__sinf(float x);',
    'nn_khronos_opencl1_base__silicon__lane':  'uint nn_khronos_opencl1_base__silicon__lane(void);',
    'nn_khronos_opencl1_base__silicon__lanes': 'uint nn_khronos_opencl1_base__silicon__lanes(void);',
    'nn_khronos_opencl1_base__silicon__block':  'uint nn_khronos_opencl1_base__silicon__block(void);',
    'nn_khronos_opencl1_base__silicon__blocks': 'uint nn_khronos_opencl1_base__silicon__blocks(void);',
    'nn_khronos_opencl1_base__silicon__lanes_sum':  'float nn_khronos_opencl1_base__silicon__lanes_sum(float part);',
    'nn_khronos_opencl1_base__silicon__lanes_max':  'float nn_khronos_opencl1_base__silicon__lanes_max(float part);',
    'nn_khronos_opencl1_base__silicon__lanes_sums': 'void nn_khronos_opencl1_base__silicon__lanes_sums(float* parts, uint n);',
    'nn_khronos_opencl1_base__silicon__lanes_trees': 'void nn_khronos_opencl1_base__silicon__lanes_trees(float* parts, uint n);',
    'khronos_opencl1_base__zzpackage_lanes_sum_each': 'float khronos_opencl1_base__zzpackage_lanes_sum_each(float part, uint width);',
    'khronos_opencl1_base__zzpackage_lanes_hadamard': 'float khronos_opencl1_base__zzpackage_lanes_hadamard(float v, uint width);',
    'khronos_opencl1_base__zzpackage_levels_stage': 'void khronos_opencl1_base__zzpackage_levels_stage(const float* table);',
    'khronos_opencl1_base__zzpackage_level4': 'float khronos_opencl1_base__zzpackage_level4(const float* table, uint e);',
    'khronos_opencl1_base__zzpackage_level8': 'float khronos_opencl1_base__zzpackage_level8(const float* table, uint e);',
    'nn_khronos_opencl1_base__silicon__half_to_float': 'float nn_khronos_opencl1_base__silicon__half_to_float(ushort h);',
    'nn_khronos_opencl1_base__silicon__dot2': 'float nn_khronos_opencl1_base__silicon__dot2(uint a, uint b, float c);',
    'khronos_opencl1_base__zzpackage_dot4': 'int khronos_opencl1_base__zzpackage_dot4(uint a, uint b, int c);',
    'khronos_opencl1_base__zzpackage_lanes_sum_each_int': 'int khronos_opencl1_base__zzpackage_lanes_sum_each_int(int part, uint width);',
    'khronos_opencl1_base__zzpackage_run16_sum': 'float khronos_opencl1_base__zzpackage_run16_sum(float part);',
    'khronos_opencl1_base__zzpackage_run8_sum': 'float khronos_opencl1_base__zzpackage_run8_sum(float part);',
    'khronos_opencl1_base__zzpackage_dot_halves_alone': 'float khronos_opencl1_base__zzpackage_dot_halves_alone(const ushort* a, const ushort* b, uint length);',
    'khronos_opencl1_base__zzpackage_a_quantise': 'uint khronos_opencl1_base__zzpackage_a_quantise(ushort h, float inverse);',
    'khronos_opencl1_base__zzpackage_a_value': 'float khronos_opencl1_base__zzpackage_a_value(int sum, float c, ushort scale, float third);',
}
FOLDS = ('nn_khronos_opencl1_base__silicon__lanes_sum', 'nn_khronos_opencl1_base__silicon__lanes_max', 'nn_khronos_opencl1_base__silicon__lanes_sums', 'nn_khronos_opencl1_base__silicon__lanes_trees', 'khronos_opencl1_base__zzpackage_lanes_sum_each',
         'khronos_opencl1_base__zzpackage_lanes_hadamard', 'khronos_opencl1_base__zzpackage_levels_stage',
         'khronos_opencl1_base__zzpackage_level4', 'khronos_opencl1_base__zzpackage_level8',
         'khronos_opencl1_base__zzpackage_lanes_sum_each_int', 'khronos_opencl1_base__zzpackage_run16_sum',
         'khronos_opencl1_base__zzpackage_run8_sum')
# ⛳ THE FOLDS WAIT FOR THE WHOLE BLOCK, as `work_group_reduce_add` does in the 2.0 family: every lane of the block reaches
#   each one, which nn's bodies already promise. The order of the sum is a tree over the lanes, the same every run.
DEFINITIONS = r'''
static inline float nn_khronos_opencl1_base__silicon__expf(float x) {
#if NN__ARITHMETIC__FAST
    return native_exp(x);
#else
    return exp(x);
#endif
}
static inline float nn_khronos_opencl1_base__silicon__sqrtf(float x) { return sqrt(x); }
static inline float nn_khronos_opencl1_base__silicon__logf(float x) {
#if NN__ARITHMETIC__FAST
    return native_log(x);
#else
    return log(x);
#endif
}
static inline float nn_khronos_opencl1_base__silicon__cosf(float x) { return cos(x); }
static inline float nn_khronos_opencl1_base__silicon__sinf(float x) { return sin(x); }
static inline uint nn_khronos_opencl1_base__silicon__lane(void)  { return (uint)get_local_id(0); }
static inline uint nn_khronos_opencl1_base__silicon__lanes(void) { return (uint)get_local_size(0); }
static inline uint nn_khronos_opencl1_base__silicon__block(void)  { return (uint)get_group_id(0); }
static inline uint nn_khronos_opencl1_base__silicon__blocks(void) { return (uint)get_num_groups(0); }
static inline float nn_khronos_opencl1_base__silicon__lanes_sum(float part, __local float* zz_lanes) {
    const uint i = (uint)get_local_id(0), n = (uint)get_local_size(0);
    uint span = 1u;
    while (span < n) span <<= 1;
    zz_lanes[i] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (span >>= 1; span > 0u; span >>= 1) {
        if (i < span && i + span < n) zz_lanes[i] = zz_lanes[i] + zz_lanes[i + span];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float all = zz_lanes[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return all;
}
static inline float nn_khronos_opencl1_base__silicon__lanes_max(float part, __local float* zz_lanes) {
    const uint i = (uint)get_local_id(0), n = (uint)get_local_size(0);
    uint span = 1u;
    while (span < n) span <<= 1;
    zz_lanes[i] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (span >>= 1; span > 0u; span >>= 1) {
        if (i < span && i + span < n) zz_lanes[i] = fmax(zz_lanes[i], zz_lanes[i + span]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float all = zz_lanes[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return all;
}
static inline void nn_khronos_opencl1_base__silicon__lanes_sums(float* parts, uint n, __local float* zz_lanes) {
    for (uint k = 0u; k < n; ++k) parts[k] = nn_khronos_opencl1_base__silicon__lanes_sum(parts[k], zz_lanes);
}
/* nn's tree over the partials: the first 64 lanes' partials of a sum into the block's shared memory, one wait, every lane
 * reads the 64 and adds them in the tree's order, one wait before the memory is used again. */
static inline void nn_khronos_opencl1_base__silicon__lanes_trees(float* parts, uint n, __local float* zz_lanes) {
    const uint i = (uint)get_local_id(0);
    for (uint k = 0u; k < n; ++k) {
        if (i < 64u) zz_lanes[i] = parts[k];
        barrier(CLK_LOCAL_MEM_FENCE);
        float t[64];
        for (uint j = 0u; j < 64u; ++j) t[j] = zz_lanes[j];
        for (uint h = 32u; h >= 1u; h /= 2u) for (uint j = 0u; j < h; ++j) t[j] = t[j] + t[j + h];
        parts[k] = t[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
/* The sum over each run of `width` lanes (a power of two dividing the block), every lane of a run its run's: a fold of
 * its own a run, all of them at once — the family's overrides' many outputs a block (nn's bodies never call it). */
static inline float khronos_opencl1_base__zzpackage_lanes_sum_each(float part, uint width, __local float* zz_lanes) {
    const uint i = (uint)get_local_id(0), first = i & ~(width - 1u), j = i - first;
    zz_lanes[i] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint span = width >> 1; span > 0u; span >>= 1) {
        if (j < span) zz_lanes[i] = zz_lanes[i] + zz_lanes[i + span];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float all = zz_lanes[first];
    barrier(CLK_LOCAL_MEM_FENCE);
    return all;
}
/* The Walsh-Hadamard transform over each run of `width` lanes (a power of two dividing the block, at most the fold's
 * scratch): lane `j` of a run gets `Σ_i (−1)^popcount(i & j) · v_i` over the run's lanes `i`, unscaled — the butterfly,
 * a stage a bit of the lane, through the fold's scratch. */
static inline float khronos_opencl1_base__zzpackage_lanes_hadamard(float v, uint width, __local float* zz_lanes) {
    const uint i = (uint)get_local_id(0);
    for (uint span = 1u; span < width; span <<= 1) {
        zz_lanes[i] = v;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float other = zz_lanes[i ^ span];
        barrier(CLK_LOCAL_MEM_FENCE);
        v = (i & span) ? other - v : v + other;
    }
    return v;
}
/* The same over integers: exact, so any order is the sum (NN-272's A, a row's integer). */
static inline int khronos_opencl1_base__zzpackage_lanes_sum_each_int(int part, uint width, __local float* zz_lanes) {
    __local int* z = (__local int*)zz_lanes;
    const uint i = (uint)get_local_id(0), first = i & ~(width - 1u), j = i - first;
    z[i] = part;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint span = width >> 1; span > 0u; span >>= 1) {
        if (j < span) z[i] = z[i] + z[i + span];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int all = z[first];
    barrier(CLK_LOCAL_MEM_FENCE);
    return all;
}
/* The sum over each run of 16 lanes, every lane of a run its run's: `lanes_sum_each(part, 16)`'s tree — spans 8, 4, 2, 1, a
 * lane adding the lane `span` past it — by the sub-group's shuffles where the program is built with Intel's sub-groups and
 * the calling kernel's sub-groups are its runs (▶ overrides/kernels.cuh's `SUB_GROUP_16_ROWS`): lane `j` adds lane `j ^ span`,
 * so lane 0 adds the tree's pairs in the tree's order and every other lane the same pairs, the two operands of an addition
 * the other way round — the same bits, an IEEE sum being commutative. No wait for the block where the shared memory's fold
 * waits a step. */
static inline float khronos_opencl1_base__zzpackage_run16_sum(float part, __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__SUB_GROUPS
    float v = part;
    v = v + intel_sub_group_shuffle_xor(v, 8u);
    v = v + intel_sub_group_shuffle_xor(v, 4u);
    v = v + intel_sub_group_shuffle_xor(v, 2u);
    v = v + intel_sub_group_shuffle_xor(v, 1u);
    return v;
#else
    return khronos_opencl1_base__zzpackage_lanes_sum_each(part, 16u, zz_lanes);
#endif
}
/* …and over each run of 8, `lanes_sum_each(part, 8)`'s tree — spans 4, 2, 1 — the same way: a sub-group of 16 two runs, a
 * lane's partners `j ^ span` within its own. */
static inline float khronos_opencl1_base__zzpackage_run8_sum(float part, __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__SUB_GROUPS
    float v = part;
    v = v + intel_sub_group_shuffle_xor(v, 4u);
    v = v + intel_sub_group_shuffle_xor(v, 2u);
    v = v + intel_sub_group_shuffle_xor(v, 1u);
    return v;
#else
    return khronos_opencl1_base__zzpackage_lanes_sum_each(part, 8u, zz_lanes);
#endif
}
static inline float nn_khronos_opencl1_base__silicon__half_to_float(ushort h) { return vload_half(0, (const half*)&h); }
/* Two rows of halves' dot by one lane: nn's `nn__reduce__zzprivate_dot_halves` — units of two elements, unit u to partial
 * u mod 64, partial i (below 32) the chain of units i, i + 64, … and partial i + 32 of units i + 32, i + 96, …, each element
 * onto its unit's chain in order, the tree's first step (i with i + 32) as they come, then its steps 16 … 1: the same fused
 * multiply-adds and adds in the same order. */
static inline float khronos_opencl1_base__zzpackage_dot_halves_alone(const __global ushort* a, const __global ushort* b, uint length) {
#pragma OPENCL FP_CONTRACT OFF
    float p[32];
    for (uint i = 0u; i < 32u; ++i) {
        float lo = 0.0f, hi = 0.0f;
        for (uint c = 2u * i; c < length; c += 128u) {
            lo = fma(vload_half(c, (const __global half*)a), vload_half(c, (const __global half*)b), lo);
            if (c + 1u < length) lo = fma(vload_half(c + 1u, (const __global half*)a), vload_half(c + 1u, (const __global half*)b), lo);
        }
        for (uint c = 2u * i + 64u; c < length; c += 128u) {
            hi = fma(vload_half(c, (const __global half*)a), vload_half(c, (const __global half*)b), hi);
            if (c + 1u < length) hi = fma(vload_half(c + 1u, (const __global half*)a), vload_half(c + 1u, (const __global half*)b), hi);
        }
        p[i] = lo + hi;
    }
    for (uint h = 16u; h >= 1u; h /= 2u) {
        for (uint i = 0u; i < h; ++i) p[i] = p[i] + p[i + h];
        if (h == 1u) break;
    }
    return p[0];
}
/* NN-272's A: a half quantised by `127 / m` and rounded half away from zero, as an int8's byte; and a row's value from its
 * integer, the combined scale first (`c = m / 127`, then `(c · s_r) · (1/127)`, then the float times it). Their products
 * are rounded each, never fused into the add after them, as nn's host body rounds them. */
static inline uint khronos_opencl1_base__zzpackage_a_quantise(ushort h, float inverse) {
#pragma OPENCL FP_CONTRACT OFF
    const float t = nn_khronos_opencl1_base__silicon__half_to_float(h) * inverse;
    const int q = t >= 0.0f ? (int)(t + 0.5f) : -(int)(-t + 0.5f);
    return (uint)(uchar)(char)q;
}
static inline float khronos_opencl1_base__zzpackage_a_value(int sum, float c, ushort scale, float third) {
#pragma OPENCL FP_CONTRACT OFF
    const float k = (c * nn_khronos_opencl1_base__silicon__half_to_float(scale)) * third;
    return (float)sum * k;
}
static inline float nn_khronos_opencl1_base__silicon__dot2(uint a, uint b, float c) {
    return (c + nn_khronos_opencl1_base__silicon__half_to_float((ushort)(a & 0xffffu)) * nn_khronos_opencl1_base__silicon__half_to_float((ushort)(b & 0xffffu)))
         + nn_khronos_opencl1_base__silicon__half_to_float((ushort)(a >> 16)) * nn_khronos_opencl1_base__silicon__half_to_float((ushort)(b >> 16));
}
'''
# ⭐ EVERY FUNCTION THE PROGRAM DEFINES IS WRITTEN WITH `<FAMILY>__INLINE`, empty unless a family's build defines it
#   (▶ the family's `KHRONOS_OPENCL1_BASE__BUILD_OPTIONS`): Intel's asks for every function inlined. `MEASURED` on a
#   Rocket Lake's UHD P750 (Intel's compute runtime 26.40, IGC 2.42; measurements/2026-11-25_nn214_intel_opencl_phoenixnap.md):
#   the whole program built, IGC keeps nn's row product (`nn__turboquant__zzprivate_rows`) a function of its own and
#   leaves out, with no error, the three kernels that call it — 179 of 182; the row product inlined, all 182, and their
#   answers nn's. The leaving out needs about twenty other kernels in the program, so a kernel built alone is no test.
INLINE_DEFINITION = '#ifndef %s\n#define %s\n#endif\n' % (INLINE, INLINE)
# ⭐ THE LEVELS HELD IN THE BLOCK'S SHARED MEMORY, before the folds' scratch — on a card whose build defines
#   `<FAMILY>__LEVELS_HELD` (▶ the family's `KHRONOS_OPENCL1_BASE__BUILD_OPTIONS`); without it a level is read from the table
#   in the card's memory, as before. The family's products stage the table (`levels_stage`: the 4 bits' 16 first, then the
#   8 bits' 256 — 272 floats) at their start, every lane of the block there, and read a level with `level4` or `level8`.
#   A kernel's scratch is `zz_scratch`; the folds' part, `zz_lanes`, begins `<FAMILY>__FOLD_AT` floats into it — past the
#   levels where held, at its start otherwise — so the 4 bits' levels are at the block's shared memory's first byte, a
#   lookup no more than its index. `MEASURED` on a Rocket Lake's UHD P750 (measurements/2026-11-25_nn214_intel_opencl_phoenixnap.md):
#   `levels_probe.py`, 64 MiB of 8-bit codes, a level from the table in memory 2.0 G codes a second, from shared memory 34.8,
#   no table 38.1 — Intel's card reads a lookup whose lanes ask for different lines a line at a time; the experts' gate and up
#   (`family_gemv.py`, narrow, 8 x 2304 x 2304 at 4 bits), the 4 bits' levels 512 floats in 984 us, at the start 865.
LEVELS = 272
LEVELS_HELD = FAMILY.upper() + '__LEVELS_HELD'
SCRATCH = FAMILY.upper() + '__SCRATCH'      # the floats of a kernel's scratch: the levels where held, and the lanes'
FOLD_AT = FAMILY.upper() + '__FOLD_AT'      # where the folds' part of it begins
LEVELS_DEFINITION = (
    '#ifdef %(held)s\n#define %(scratch)s %(both)d\n#define %(fold)s %(levels)du\n'
    'static inline void khronos_opencl1_base__zzpackage_levels_stage(const __global float* table, __local float* zz_lanes) {\n'
    '    __local float* held = zz_lanes - %(levels)du;\n'
    '    for (uint e = (uint)get_local_id(0); e < %(levels)du; e += (uint)get_local_size(0)) held[e] = table[e < 16u ? 256u + e : e - 16u];\n'
    '    barrier(CLK_LOCAL_MEM_FENCE);\n}\n'
    'static inline float khronos_opencl1_base__zzpackage_level4(const __global float* table, uint e, __local float* zz_lanes) {\n'
    '    return (zz_lanes - %(levels)du)[e];\n}\n'
    'static inline float khronos_opencl1_base__zzpackage_level8(const __global float* table, uint e, __local float* zz_lanes) {\n'
    '    return (zz_lanes - %(eight)du)[e];\n}\n'
    '#else\n#define %(scratch)s %(lanes)d\n#define %(fold)s 0u\n'
    'static inline void khronos_opencl1_base__zzpackage_levels_stage(const __global float* table, __local float* zz_lanes) { }\n'
    'static inline float khronos_opencl1_base__zzpackage_level4(const __global float* table, uint e, __local float* zz_lanes) {\n'
    '    return table[256u + e];\n}\n'
    'static inline float khronos_opencl1_base__zzpackage_level8(const __global float* table, uint e, __local float* zz_lanes) {\n'
    '    return table[e];\n}\n'
    '#endif\n' % {'held': LEVELS_HELD, 'scratch': SCRATCH, 'fold': FOLD_AT, 'both': LANES_MAX + LEVELS, 'lanes': LANES_MAX,
                   'levels': LEVELS, 'eight': LEVELS - 16})
# ⭐ NN-272's `dot4`, written after the preprocessing as the read-only arenas' are, so its `#ifdef` is the card build's
#   (▶ khronos_opencl1_base/nn.cuh, which defines `KHRONOS_OPENCL1_BASE__DP4A` for a card with `dp4a`)
DOT4_DEFINITION = r'''
/* Four int8 products and `c`: `dp4a` where the card has it (an NVIDIA card from compute capability 6.1, the build defining
 * `KHRONOS_OPENCL1_BASE__DP4A`, ▶ nn.cuh), four byte products otherwise — the same integer. */
static inline int khronos_opencl1_base__zzpackage_dot4(uint a, uint b, int c) {
#ifdef KHRONOS_OPENCL1_BASE__DP4A
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return c + (int)(char)(a & 0xFFu) * (int)(char)(b & 0xFFu) + (int)(char)((a >> 8) & 0xFFu) * (int)(char)((b >> 8) & 0xFFu)
             + (int)(char)((a >> 16) & 0xFFu) * (int)(char)((b >> 16) & 0xFFu) + (int)(char)(a >> 24) * (int)(char)(b >> 24);
#endif
}
'''
# an address the family handed out: its arena in the bits above the offset, as `khronos_opencl1_base/sys.cuh` writes it
AT_DEFINITION = ('static inline __global uchar* %s(__global uchar* const* zz_arena, ulong a) {\n'
                 '    return a == 0ul ? (__global uchar*)0 : zz_arena[(a >> 40) & %dul] + (a & 0xFFFFFFFFFFul);\n}\n'
                 % (AT, ARENAS - 1))
# ⭐ AND THE SAME FROM THE READ-ONLY ARENAS: chosen by a switch, each case one of the kernel's own arguments, so a compiler
#   follows the pointer to the `const restrict` argument it came from — an index into the array would hide it
RO_AT_DEFINITION = ('#ifdef %s\n'
                    'static inline const __global uchar* %s(const __global uchar* const* zz_ro, ulong a) {\n'
                    '    if (a == 0ul) return (const __global uchar*)0;\n'
                    '    const ulong off = a & 0xFFFFFFFFFFul;\n'
                    '    switch ((uint)((a >> 40) & %dul)) {\n%s    }\n}\n'
                    '#else\n'
                    'static inline const __global uchar* %s(const __global uchar* const* zz_ro, ulong a) {\n'
                    '    return a == 0ul ? (const __global uchar*)0 : zz_ro[(a >> 40) & %dul] + (a & 0xFFFFFFFFFFul);\n}\n'
                    '#endif\n'
                    % (READ_ONLY, RO_AT, ARENAS - 1,
                       ''.join('    %s: return zz_ro[%d] + off;\n' % ('default' if k == ARENAS - 1 else 'case %du' % k, k)
                               for k in range(ARENAS)),
                       RO_AT, ARENAS - 1))


def preprocess(text, tmp, dial):
    tu = os.path.join(tmp, 'tu.c')
    open(tu, 'w').write(text)
    r = subprocess.run([two.CPP, '-E', '-P', '-x', 'c', '-nostdinc', '-undef', '-D__OPENCL_C_VERSION__=120'] + dial +
                       ['-I', tmp, tu], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit('⛔ the card side would not preprocess as OpenCL C 1.2:\n' + r.stderr[:2000])
    return r.stdout


def flatten(with_doors, dial):
    """The card side as one C text: the same includes as the 2.0 generator, the family's functions as prototypes."""
    top = open(os.path.join(two.PK, 'manifest__gpu.cuh'), encoding='utf-8').read()
    zero = re.findall(r'^#include "([^"]+)"', top[:top.index('/manifest__gpu.cuh"')], re.M)
    first = [s for n, s in SILICON.items()]
    lines = [SPELLINGS, ANSWERS, '#include "%s"' % os.path.join(two.PK, 'nn', 'contracts', 'defaults.cuh')] + first + [
        '#include "%s"' % os.path.join(two.PK, 'nn', 'contracts', 'abi', 'gpu.cuh'),
        'nn__gemm_tile nn_khronos_opencl1_base__silicon__gemm_tile(void);']
    lines += ['#include "%s"' % os.path.join(two.PK, f) for f in zero if not f.endswith('/manifest__gpu.cuh')]
    for p in with_doors:
        own = open(os.path.join(two.PK, p, 'manifest__gpu.cuh'), encoding='utf-8').read()
        for inc in re.findall(r'^#include "([^"]+)"', own, re.M):
            inc = 'gpu/kernels/kernels.cuh' if inc == 'gpu/doors.cuh' else inc
            lines.append('#include "%s"' % os.path.join(two.PK, p, inc))
    lines.append('#include "%s"' % OVERRIDES)
    tmp = tempfile.mkdtemp()
    for name, body in two.FAKE.items():
        open(os.path.join(tmp, name), 'w').write(body)
    return preprocess('\n'.join(lines) + '\n', tmp, dial), tmp


def override_rows():
    """The family's own kernels (`overrides/kernels.cuh`): each row's body and parameters, run on every lane as a wide door's."""
    text = open(OVERRIDES, encoding='utf-8').read()
    block = text[text.index('#define %s__OVERRIDE_ROWS(X)' % FAMILY.upper()):]
    return [(body, params, ('NN__GPU__ZZPRIVATE_WIDE', body, [re.findall(r'(\w+)\s*$', x.strip())[0] for x in params.split(',')]))
            for body, params in re.findall(r'X\((\w+),\s*\(([^)]*)\)\)', block)]


def read_only_rows():
    """The family's kernels that read through the read-only arenas (`overrides/kernels.cuh`'s `READ_ONLY_ROWS`), by kernel."""
    text = open(OVERRIDES, encoding='utf-8').read()
    at = text.find('#define %s__READ_ONLY_ROWS(X)' % FAMILY.upper())
    return set() if at < 0 else {b + '__kernel' for b in re.findall(r'X\((\w+)\)', text[at:].split('\n\n', 1)[0])}


def sub_group_16_rows():
    """The family's kernels that run as sub-groups of 16 lanes (`overrides/kernels.cuh`'s `SUB_GROUP_16_ROWS`), by kernel."""
    text = open(OVERRIDES, encoding='utf-8').read()
    at = text.find('#define %s__SUB_GROUP_16_ROWS(X)' % FAMILY.upper())
    return set() if at < 0 else {b + '__kernel' for b in re.findall(r'X\((\w+)\)', text[at:].split('\n\n', 1)[0])}


def to_const(cast):
    """Whether a cast makes a pointer to `const`."""
    t = cast.to_type.type
    return isinstance(t, c_ast.PtrDecl) and 'const' in getattr(t.type, 'quals', [])


def kernel(fn, params, run):
    """A door row's kernel as a plain C function `<fn>__kernel`: its addresses arrive as numbers and become pointers."""
    form, body, names = run
    kparams, unpack = [], []
    for prm in [x.strip() for x in params.split(',')]:
        name = re.findall(r'(\w+)\s*$', prm)[0]
        ctype = prm[:len(prm) - len(name)].strip()
        if ctype.endswith('*'):
            kparams.append('ulong %s__address' % name)
            unpack.append('    %s %s = (%s)%s__address;' % (ctype, name, ctype, name))
        else:
            kparams.append('%s %s' % (ctype, name))
    rest = ', '.join(names[2:])
    call = {'NN__GPU__ZZPRIVATE_WIDE':     '(void)%s(%s);' % (body, ', '.join(names)),
            'NN__GPU__ZZPRIVATE_PLAIN':    '(void)%s(%s);' % (body, ', '.join(names)),
            'NN__GPU__ZZPRIVATE_AS_INT':   'const uint64_t answer = (uint64_t)(uint32_t)%s(%s);\n'
                                           '    if (%s) *%s = %s | answer;' % (body, rest, FIRST, names[0], names[1]),
            'NN__GPU__ZZPRIVATE_AS_FLOAT': 'const uint64_t answer = (uint64_t)nn__result__zzpackage_float_bits((float)%s(%s));\n'
                                           '    if (%s) *%s = %s | answer;' % (body, rest, FIRST, names[0], names[1])}.get(form)
    if call is None:
        sys.exit('⛔ %s: its __RUNS form %s is not one this generator knows' % (fn, form))
    guard = '    if (!(%s)) return;\n' % FIRST if form == 'NN__GPU__ZZPRIVATE_PLAIN' else ''
    return 'void %s__kernel(%s) {\n%s\n%s    %s\n}\n' % (fn, ', '.join(kparams), '\n'.join(unpack), guard, call)


# ── THE SPACES ───────────────────────────────────────────────────────────────────────────────────────────────
class Space:
    """One pointer level's space, unknown until something fixes it; spaces that must agree are merged."""
    __slots__ = ('up', 'fixed', 'why')

    def __init__(self, fixed=None, why=''):
        self.up, self.fixed, self.why = self, fixed, why

    def root(self):
        s = self
        while s.up is not s:
            s.up = s.up.up
            s = s.up
        return s


class Clash(Exception):
    pass


def unify(a, b, where):
    if a is None or b is None:
        return
    for x, y in zip(a, b):
        rx, ry = x.root(), y.root()
        if rx is ry:
            continue
        if rx.fixed and ry.fixed and rx.fixed != ry.fixed:
            raise Clash('%s: a pointer is both %s (%s) and %s (%s)' % (where, rx.fixed, rx.why, ry.fixed, ry.why))
        if rx.fixed is None:
            rx, ry = ry, rx
        ry.up = rx


def depth(t):
    """How many pointer or array levels a declared type has."""
    n = 0
    while isinstance(t, (c_ast.PtrDecl, c_ast.ArrayDecl)):
        n, t = n + 1, t.type
    return n


def fresh(n, fixed=None, why=''):
    return [Space(fixed, why) for _ in range(n)]


def is_null(e):
    return isinstance(e, c_ast.Constant) and re.fullmatch(r'0[uUlL]*', e.value) is not None or \
        isinstance(e, c_ast.Cast) and depth(e.to_type.type) > 0 and is_null(e.expr)


class Program:
    def __init__(self, ast, structs):
        self.ast, self.structs = ast, structs
        self.funcs = {e.decl.name: e for e in ast.ext if isinstance(e, c_ast.FuncDef)}
        self.globals = {e.name: e for e in ast.ext if isinstance(e, c_ast.Decl) and e.name
                        and not isinstance(e.type, c_ast.FuncDecl)}
        self.chain = {}        # id(Decl or Cast) -> [Space]
        self.ret = {}          # function -> [Space] of what it returns
        self.casts = {}        # function -> [Cast] of a number into a pointer
        self.calls = {}        # function -> {callee}
        self.folds = set()     # functions calling a fold directly

    # ── declarations ──
    def declare(self, d, local):
        n = depth(d.type)
        if n == 0:
            return None
        if isinstance(d.type, c_ast.ArrayDecl):
            # an array is where it is declared: a body's is the lane's own, the program's top `__constant`; an array of
            # pointers keeps its elements' spaces open
            levels, t = [], d.type
            while isinstance(t, c_ast.ArrayDecl):
                levels.append(Space(P if local else C, 'the array %s' % d.name))
                t = t.type
            levels += fresh(depth(t))
            c = levels
        else:
            c = fresh(n)
        self.chain[id(d)] = c
        return c

    # ── expressions ──
    def storage(self, e, scope):
        """The space an lvalue lives in."""
        if isinstance(e, c_ast.ID):
            d = self.lookup(e.name, scope)
            if d is not None and d.name in self.globals and self.globals[d.name] is d:
                return Space(C, 'the table %s' % d.name)
            return Space(P, 'the variable %s' % e.name)
        if isinstance(e, c_ast.ArrayRef):
            c = self.type_of(e.name, scope)
            return c[0] if c else Space(P, 'an element')
        if isinstance(e, c_ast.UnaryOp) and e.op == '*':
            c = self.type_of(e.expr, scope)
            return c[0] if c else Space(P, 'a dereference')
        if isinstance(e, c_ast.StructRef):
            if e.type == '->':
                c = self.type_of(e.name, scope)
                return c[0] if c else Space(P, 'a member')
            return self.storage(e.name, scope)
        return Space(P, 'a value')

    def member(self, e, scope):
        """A struct member's own levels, when it is an array."""
        name = e.field.name
        for fields in self.structs.values():
            if name in fields:
                n = fields[name]
                if n == 0:
                    return None
                return [self.storage(e, scope)] + fresh(n - 1)
        return None

    def lookup(self, name, scope):
        for frame in reversed(scope):
            if name in frame:
                return frame[name]
        return self.globals.get(name)

    def type_of(self, e, scope):
        fn = scope[0]['__function__']
        if e is None:
            return None
        if isinstance(e, c_ast.ID):
            d = self.lookup(e.name, scope)
            if d is None:
                return None
            if id(d) not in self.chain and d.name in self.globals and self.globals[d.name] is d:
                self.declare(d, False)
            return self.chain.get(id(d))
        if isinstance(e, c_ast.Constant):
            return None
        if isinstance(e, c_ast.UnaryOp):
            if e.op == '&':
                inner = e.expr
                if isinstance(inner, c_ast.ArrayRef):
                    self.type_of(inner.subscript, scope)
                    return self.type_of(inner.name, scope)
                if isinstance(inner, c_ast.UnaryOp) and inner.op == '*':
                    return self.type_of(inner.expr, scope)
                below = self.type_of(inner, scope) or []
                return [self.storage(inner, scope)] + below
            c = self.type_of(e.expr, scope)
            if e.op == '*':
                return c[1:] if c and len(c) > 1 else None
            if e.op in ('p++', 'p--', '++', '--'):
                return c
            return None
        if isinstance(e, c_ast.BinaryOp):
            l, r = self.type_of(e.left, scope), self.type_of(e.right, scope)
            if e.op in ('+', '-'):
                if l and not r:
                    return l
                if r and not l:
                    return r
            return None
        if isinstance(e, c_ast.Assignment):
            l, r = self.type_of(e.lvalue, scope), self.type_of(e.rvalue, scope)
            if e.op == '=' and l and r:
                unify(l, r, fn)
            return l
        if isinstance(e, c_ast.TernaryOp):
            self.type_of(e.cond, scope)
            a, b = self.type_of(e.iftrue, scope), self.type_of(e.iffalse, scope)
            if a and b:
                unify(a, b, fn)
            return a or b
        if isinstance(e, c_ast.Cast):
            inner = self.type_of(e.expr, scope)
            n = depth(e.to_type.type)
            if n == 0:
                return None
            if inner is None and not is_null(e.expr):
                # ⭐ A NUMBER BECOMES A POINTER ONLY AS AN ADDRESS THE FAMILY HANDED OUT: the card's memory, an arena's
                c = [Space(G, 'an address')] + fresh(n - 1)
                self.casts.setdefault(fn, []).append(e)
            elif inner is None:
                c = fresh(n)
            else:
                c = inner[:n] + fresh(max(0, n - len(inner)))
            self.chain[id(e)] = c
            return c
        if isinstance(e, c_ast.FuncCall):
            name = e.name.name if isinstance(e.name, c_ast.ID) else None
            args = e.args.exprs if e.args else []
            got = [self.type_of(a, scope) for a in args]
            if name in self.funcs:
                self.calls.setdefault(fn, set()).add(name)
                params = self.params(name)
                for i, (pc, ac) in enumerate(zip(params, got)):
                    if pc and ac:
                        unify(pc, ac, '%s, calling %s (argument %d)' % (fn, name, i + 1))
                return self.ret.get(name)
            if name in FOLDS:
                self.folds.add(fn)
                if name in ('nn_khronos_opencl1_base__silicon__lanes_sums', 'nn_khronos_opencl1_base__silicon__lanes_trees') and got and got[0]:
                    unify(got[0], [Space(P, 'the folds\' parts')], '%s, calling %s' % (fn, name))
            return None
        if isinstance(e, c_ast.ArrayRef):
            self.type_of(e.subscript, scope)
            c = self.type_of(e.name, scope)
            return c[1:] if c and len(c) > 1 else None
        if isinstance(e, c_ast.StructRef):
            self.type_of(e.name, scope)
            return self.member(e, scope)
        if isinstance(e, c_ast.ExprList):
            c = None
            for x in e.exprs:
                c = self.type_of(x, scope)
            return c
        if isinstance(e, c_ast.InitList):
            for x in e.exprs:
                self.type_of(x, scope)
            return None
        if isinstance(e, c_ast.CompoundLiteral):
            self.type_of(e.init, scope)
            return None
        if isinstance(e, (c_ast.Typename, c_ast.TypeDecl)):
            return None
        for _, child in e.children():
            self.type_of(child, scope)
        return None

    # ── statements ──
    def params(self, name):
        f = self.funcs[name]
        if name not in self.ret:
            self.ret[name] = fresh(depth(f.decl.type.type))
            for p in self.param_decls(f):
                self.declare(p, True)
        return [self.chain.get(id(p)) for p in self.param_decls(f)]

    @staticmethod
    def param_decls(f):
        ps = f.decl.type.args.params if f.decl.type.args else []
        return [p for p in ps if isinstance(p, c_ast.Decl)]

    def walk(self, s, scope):
        fn = scope[0]['__function__']
        if s is None:
            return
        if isinstance(s, c_ast.Compound):
            scope.append({})
            for item in s.block_items or []:
                self.walk(item, scope)
            scope.pop()
        elif isinstance(s, c_ast.Decl):
            if isinstance(s.type, c_ast.FuncDecl):
                return
            c = self.declare(s, True)
            scope[-1][s.name] = s
            if s.init is not None:
                if isinstance(s.init, c_ast.InitList) and c and isinstance(s.type, c_ast.ArrayDecl):
                    for x in s.init.exprs:
                        xc = self.type_of(x, scope)
                        if xc and len(c) > 1:
                            unify(c[1:], xc, fn)
                else:
                    ic = self.type_of(s.init, scope)
                    if c and ic:
                        unify(c, ic, '%s, %s' % (fn, s.name))
        elif isinstance(s, c_ast.DeclList):
            for d in s.decls:
                self.walk(d, scope)
        elif isinstance(s, c_ast.For):
            scope.append({})
            if isinstance(s.init, c_ast.DeclList):
                self.walk(s.init, scope)
            else:
                self.type_of(s.init, scope)
            self.type_of(s.cond, scope)
            self.type_of(s.next, scope)
            self.walk(s.stmt, scope)
            scope.pop()
        elif isinstance(s, c_ast.Return):
            c = self.type_of(s.expr, scope)
            if c:
                unify(self.ret[fn], c, '%s, its return' % fn)
        elif isinstance(s, (c_ast.If, c_ast.While, c_ast.DoWhile, c_ast.Switch)):
            self.type_of(s.cond, scope)
            for attr in ('iftrue', 'iffalse', 'stmt'):
                if hasattr(s, attr):
                    self.walk(getattr(s, attr), scope)
        elif isinstance(s, (c_ast.Case, c_ast.Default)):
            if isinstance(s, c_ast.Case):
                self.type_of(s.expr, scope)
            for x in s.stmts or []:
                self.walk(x, scope)
        elif isinstance(s, c_ast.Label):
            self.walk(s.stmt, scope)
        elif isinstance(s, (c_ast.Break, c_ast.Continue, c_ast.EmptyStatement, c_ast.Goto, c_ast.Pragma,
                            c_ast.StaticAssert)):
            return
        else:
            self.type_of(s, scope)

    def reach(self, roots):
        """The functions the kernels reach, through a plain read of their calls."""
        seen, todo = set(), list(roots)
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)

            class V(c_ast.NodeVisitor):
                def visit_FuncCall(self, node):
                    if isinstance(node.name, c_ast.ID) and node.name.name in prog.funcs:
                        todo.append(node.name.name)
                    self.generic_visit(node)
            prog = self
            V().visit(self.funcs[n].body)
        return seen

    def infer(self, roots):
        self.reached = self.reach(roots)
        # ⛳ A FUNCTION IS READ AFTER EVERYTHING IT CALLS, so a call's answer has its spaces already
        order, done = [], set()

        def visit(n):
            if n in done:
                return
            done.add(n)
            for c in sorted(self.callees(n)):
                visit(c)
            order.append(n)
        for r in sorted(roots):
            visit(r)
        for n in order:
            self.params(n)
            scope = [{'__function__': n}]
            for p in self.param_decls(self.funcs[n]):
                scope[0][p.name] = p
            self.walk(self.funcs[n].body, scope)
        # the kernels' addresses and the folds, carried up to every caller
        self.needs_arena = {n for n in self.reached if self.casts.get(n)}
        self.needs_lanes = set(self.folds)
        grew = True
        while grew:
            grew = False
            for n in self.reached:
                cs = self.calls.get(n, set())
                if n not in self.needs_arena and cs & self.needs_arena:
                    self.needs_arena.add(n); grew = True
                if n not in self.needs_lanes and cs & self.needs_lanes:
                    self.needs_lanes.add(n); grew = True

    def read_only(self, ro_roots, roots):
        """The read-only kernels' addresses turned into pointers to `const` (▶ 4b), and the functions that hand the
        read-only arenas down to them. ⛳ A FUNCTION BOTH KINDS OF KERNEL REACH WOULD NEED A COPY FOR EACH, so it stops the
        build: another kernel would read through arenas it was never promised."""
        mine = self.reach(ro_roots)
        others = self.reach([r for r in roots if r not in ro_roots])
        self.ro_casts = {n: {id(c) for c in self.casts.get(n, []) if to_const(c)} for n in mine}
        self.ro_casts = {n: ids for n, ids in self.ro_casts.items() if ids}
        self.needs_ro = set(self.ro_casts)
        grew = True
        while grew:
            grew = False
            for n in mine:
                if n not in self.needs_ro and self.calls.get(n, set()) & self.needs_ro:
                    self.needs_ro.add(n); grew = True
        both = sorted(self.needs_ro & others)
        if both:
            sys.exit('⛔ %s: reached by a read-only kernel and by another, and it reads through the read-only arenas — '
                     'it would need a copy for each' % ', '.join(both))

    def callees(self, n):
        out = set()

        class V(c_ast.NodeVisitor):
            def visit_FuncCall(self, node):
                if isinstance(node.name, c_ast.ID) and node.name.name in funcs:
                    out.add(node.name.name)
                self.generic_visit(node)
        funcs = self.funcs
        V().visit(self.funcs[n].body)
        out.discard(n)
        return out


# ── WRITING IT ───────────────────────────────────────────────────────────────────────────────────────────────
def qualify(t, chain):
    """Put each level's space onto the type that level points at; a lane's own is what no qualifier means."""
    level = 0
    while isinstance(t, (c_ast.PtrDecl, c_ast.ArrayDecl)) and level < len(chain):
        s = chain[level].root().fixed
        inner = t.type
        if isinstance(t, c_ast.PtrDecl) and s in (G, C) and hasattr(inner, 'quals') and s not in inner.quals:
            inner.quals.append(s)
        t, level = inner, level + 1


def constant_top(d):
    """A variable at the program's top lives in `__constant`, the only space 1.2 lets it have."""
    t = d.type
    while isinstance(t, (c_ast.PtrDecl, c_ast.ArrayDecl)):
        if isinstance(t, c_ast.PtrDecl):
            sys.exit('⛔ %s: a pointer at the program\'s top — OpenCL C 1.2 has no space for it' % d.name)
        t = t.type
    if C not in t.quals:
        t.quals.append(C)


def hidden_param(text):
    return c_parser.CParser().parse(PARSE_ONLY + 'void f(%s);' % text).ext[-1].type.args.params[0]


def rewrite(prog, roots):
    lanes_param = hidden_param('float* zz_lanes')
    lanes_param.type.type.quals.append('__local')
    arena_param = hidden_param('uchar* const* zz_arena')
    arena_param.type.type.type.quals.append(G)
    ro_param = hidden_param('const uchar* const* zz_ro')
    ro_param.type.type.type.quals.append(G)
    # the spaces, onto every declaration and cast in reach
    for n in prog.reached:
        f = prog.funcs[n]
        qualify(f.decl.type.type, prog.ret.get(n, []))

        class V(c_ast.NodeVisitor):
            def visit_Decl(self, node):
                if id(node) in prog.chain:
                    qualify(node.type, prog.chain[id(node)])
                self.generic_visit(node)

            def visit_Cast(self, node):
                if id(node) in prog.chain:
                    qualify(node.to_type.type, prog.chain[id(node)])
                self.generic_visit(node)

            def visit_FuncCall(self, node):
                self.generic_visit(node)
                name = node.name.name if isinstance(node.name, c_ast.ID) else None
                extra = []
                if name in prog.needs_arena:
                    extra.append(c_ast.ID('zz_arena'))
                if name in prog.needs_ro:
                    extra.append(c_ast.ID('zz_ro'))
                if name in prog.needs_lanes or name in FOLDS:
                    extra.append(c_ast.ID('zz_lanes'))
                if extra:
                    if node.args is None:
                        node.args = c_ast.ExprList([])
                    node.args.exprs.extend(extra)
        V().visit(f)
        for p in prog.param_decls(f):
            if id(p) in prog.chain:
                qualify(p.type, prog.chain[id(p)])
        # ⭐ A NUMBER INTO A POINTER: the arena's pointer plus the offset — a read-only kernel's pointer to `const`, the
        #   read-only arena's (▶ 4b)
        ro = prog.ro_casts.get(n, set())
        for cast in prog.casts.get(n, []):
            at, arena = (RO_AT, 'zz_ro') if id(cast) in ro else (AT, 'zz_arena')
            cast.expr = c_ast.FuncCall(c_ast.ID(at), c_ast.ExprList([c_ast.ID(arena), cast.expr]))
        if n not in roots:
            args = f.decl.type.args
            if args is None or (len(args.params) == 1 and isinstance(args.params[0], c_ast.Typename)):
                f.decl.type.args = args = c_ast.ParamList([])
            if n in prog.needs_arena:
                args.params.append(arena_param)
            if n in prog.needs_ro:
                args.params.append(ro_param)
            if n in prog.needs_lanes:
                args.params.append(lanes_param)


def mentions(e, names):
    found = []

    class V(c_ast.NodeVisitor):
        def visit_ID(self, node):
            if node.name in names:
                found.append(node.name)
    V().visit(e)
    return bool(found)


def write(prog, roots, ext_skip, raw_typedefs, definitions, sub_group_16=frozenset()):
    gen = c_generator.CGenerator()
    out, written = [], set()
    for i, e in enumerate(prog.ast.ext):
        if i < ext_skip:
            continue
        if isinstance(e, c_ast.Decl) and isinstance(e.type, c_ast.FuncDecl):
            if e.name in SILICON or e.name == 'nn_khronos_opencl1_base__silicon__gemm_tile':
                if e.name not in written:
                    written.add(e.name)
                    if e.name == 'nn_khronos_opencl1_base__silicon__expf':
                        out.append(INLINE_DEFINITION + definitions + AT_DEFINITION + RO_AT_DEFINITION + LEVELS_DEFINITION + DOT4_DEFINITION)
                    if e.name == 'nn_khronos_opencl1_base__silicon__gemm_tile':
                        out.append('static inline nn__gemm_tile nn_khronos_opencl1_base__silicon__gemm_tile(void) { nn__gemm_tile t = {1u, 4u}; return t; }\n')
                continue
            # ⛳ A PROTOTYPE IS WRITTEN FROM ITS DEFINITION, which carries the spaces and the hidden parameters
            if e.name in prog.funcs and e.name in prog.reached:
                out.append(gen.visit(prog.funcs[e.name].decl) + ';\n')
            continue
        if isinstance(e, c_ast.StaticAssert) and mentions(e.cond, prog.globals):
            # ⛳ A CHECK ON A TABLE'S VALUE IS THE HOST'S: there the table is a constant expression, here a `__constant`
            #   variable, which C does not fold
            continue
        if isinstance(e, c_ast.FuncDef):
            n = e.decl.name
            if n not in prog.reached:
                continue
            text = gen.visit(e)
            if n in roots:
                params = ', '.join('__global uchar* zz_a%d' % k for k in range(ARENAS))
                ro_params, ro_set = '', ''
                if n in prog.needs_ro:
                    # ⭐ THE ARENAS A SECOND TIME, `const restrict`, after the first: the launch hands every argument
                    #   past the door's its arena (▶ the family's `nn.cuh`)
                    ro_params = '\n#ifdef %s\n, %s\n#endif\n' % (
                        READ_ONLY, ', '.join('const __global uchar* restrict zz_r%d' % k for k in range(ARENAS)))
                    ro_set = '#ifdef %s\n  const __global uchar* zz_ro[%d] = {%s};\n#else\n  const __global uchar* zz_ro[%d] = {%s};\n#endif\n' % (
                        READ_ONLY, ARENAS, ', '.join('zz_r%d' % k for k in range(ARENAS)),
                        ARENAS, ', '.join('zz_a%d' % k for k in range(ARENAS)))
                text = re.sub(r'^void %s\((.*?)\)\n\{' % re.escape(n),
                              lambda m: '__kernel void %s(%s%s%s)\n{\n%s%s%s' % (
                                  n, m.group(1) + ', ' if m.group(1) not in ('', 'void') else '', params, ro_params,
                                  '  __global uchar* zz_arena[%d] = {%s};\n' % (ARENAS, ', '.join('zz_a%d' % k for k in range(ARENAS)))
                                  if n in prog.needs_arena else '', ro_set,
                                  '  __local float zz_scratch[%s];\n  __local float* zz_lanes = zz_scratch + %s;\n' % (SCRATCH, FOLD_AT)
                                  if n in prog.needs_lanes else ''),
                              text, count=1, flags=re.S)
            if n in sub_group_16:
                # ⭐ A KERNEL WHOSE RUNS ARE SUB-GROUPS: 16 lanes on a card built with Intel's sub-groups (▶ `run16_sum`)
                text = '#ifdef %s\n__attribute__((intel_reqd_sub_group_size(16)))\n#endif\n' % SUB_GROUPS + text
            out.append(text)
            continue
        if isinstance(e, c_ast.Typedef) and e.name in raw_typedefs:
            out.append(raw_typedefs[e.name])
            continue
        if isinstance(e, c_ast.Decl) and e.name and e.name in prog.globals:
            constant_top(e)
        out.append(gen.visit(e) + (';\n' if not isinstance(e, (c_ast.FuncDef, c_ast.Pragma)) else '\n'))
    text = ''.join(out)
    # ⛳ `_Alignof` IS WRITTEN `__alignof__`, as the 2.0 generator spells it: C11's keyword is the parser's, and
    #   Qualcomm's compiler refuses it in OpenCL C 1.2 (`MEASURED` on the Adreno 660, an implicit function there:
    #   measurements/2026-11-12_nn187_opencl1_adreno_razer_edge.md)
    # a function written `inline static` takes the family's inlining; one that asks for none (`_Noreturn`, below) does not
    text = re.sub(r'^inline static ', 'inline static %s ' % INLINE, text, flags=re.M)
    return text.replace('_Noreturn ', '__attribute__((noinline)) ').replace('_Alignof(', '__alignof__(')


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with_doors = [p for p in two.packages() if os.path.isfile(os.path.join(two.PK, p, 'gpu', 'doors.cuh'))]
    fast = os.environ.get('SILVANN_NN_ARITHMETIC_FAST')
    dial = ['-DNN__ARITHMETIC__FAST=%s' % fast] if fast else []
    source, tmp = flatten(with_doors, dial)
    roots = []
    for p in with_doors:
        r = two.runs(p)
        for fn, params in two.rows(p):
            if fn not in r:
                sys.exit('⛔ %s has a door row and no __RUNS line' % fn)
            if r[fn][0] == 'NN__GPU__ZZPRIVATE_BY_ROW':
                continue
            source += kernel(fn, params, r[fn])
            roots.append(fn + '__kernel')
    own = override_rows()
    for fn, params, run in own:
        source += kernel(fn, params, run)
        roots.append(fn + '__kernel')
    ro_roots = read_only_rows()
    sg_roots = sub_group_16_rows()
    if sg_roots - set(roots):
        sys.exit('⛔ SUB_GROUP_16_ROWS names a kernel the program does not have: %s' % ', '.join(sorted(sg_roots - set(roots))))
    if ro_roots - set(roots):
        sys.exit('⛔ READ_ONLY_ROWS names a kernel the program does not have: %s' % ', '.join(sorted(ro_roots - set(roots))))
    # ⛳ A TYPE WITH AN ALIGNMENT IS WRITTEN AS IT WAS: the parser takes no attributes, so it reads one without and the
    #   writer puts back the original
    raw = {}

    def strip(m):
        raw[m.group(2)] = m.group(0) + '\n'
        return m.group(0).replace(m.group(1), '')
    source = re.sub(r'typedef struct (__attribute__\(\(aligned\(\d+\)\)\)) \{[^{}]*\} (\w+);', strip, source)
    if '__attribute__' in source:
        sys.exit('⛔ an attribute the 1.2 generator does not carry: ' +
                 source[source.index('__attribute__') - 60:source.index('__attribute__') + 60])
    parse_text = PARSE_ONLY + source
    try:
        ast = c_parser.CParser().parse(parse_text, '<card side>')
    except Exception as err:   # noqa: BLE001 — the parser's own message names the line
        m = re.search(r':(\d+):', str(err))
        line = int(m.group(1)) if m else 0
        sys.exit('⛔ the card side would not parse: %s\n%s' % (err, '\n'.join(parse_text.split('\n')[max(0, line - 3):line + 2])))
    skip = len(c_parser.CParser().parse(PARSE_ONLY).ext)
    structs = {}
    for e in ast.ext:
        t = e.type if isinstance(e, (c_ast.Typedef, c_ast.Decl)) else None
        while t is not None and not isinstance(t, c_ast.Struct):
            t = getattr(t, 'type', None)
        if isinstance(t, c_ast.Struct) and t.decls:
            structs[t.name or e.name] = {d.name: depth(d.type) for d in t.decls}
            for d in t.decls:
                if isinstance(d.type, c_ast.PtrDecl):
                    sys.exit('⛔ the struct %s holds a pointer (%s): a 1.2 card cannot be handed one' % (t.name or e.name, d.name))
    prog = Program(ast, structs)
    try:
        prog.infer(roots)
    except Clash as clash:
        sys.exit('⛔ %s — this function would need a copy for each space' % clash)
    prog.read_only(ro_roots, roots)
    rewrite(prog, set(roots))
    definitions = preprocess('#include "%s"\n%s' % (os.path.join(two.PK, 'nn', 'contracts', 'defaults.cuh'), DEFINITIONS), tmp, dial)
    text = two.long_literals(write(prog, set(roots), skip, raw, definitions, sg_roots))   # ▶ the 2.0 generator's LONG_LONG
    if os.path.exists(two.CLANG):
        cl = os.path.join(tmp, 'k.cl'); open(cl, 'w').write(text)
        for macro in ([], ['-D' + READ_ONLY]):   # the program both ways a card builds it
            c = subprocess.run([two.CLANG, '-x', 'cl', '-cl-std=CL1.2', '-target', 'amdgcn-amd-amdhsa', '-mcpu=gfx906',
                                '-fsyntax-only', '-w'] + macro + [cl], capture_output=True, text=True)
            if c.returncode != 0:
                sys.exit('⛔ the kernels are not valid OpenCL C 1.2%s:\n' % (' with ' + macro[0] if macro else '') + c.stderr[:3000])
    lit = ''.join('    "%s\\n"\n' % l.replace('\\', '\\\\').replace('"', '\\"') for l in text.split('\n'))
    with open(sys.argv[1], 'w') as f:
        f.write('/* GENERATED by scripts/opencl1_kernel_source.py — do not edit, and do not check in. */\n'
                'extern "C" const char %s__kernel_source[];\n'
                'extern "C" const char %s__kernel_source[] =\n%s;\n'
                '/* how many kernels it holds: the family sizes its table of made kernels from this */\n'
                'extern "C" const unsigned %s__kernel_count;\n'
                'extern "C" const unsigned %s__kernel_count = %du;\n' % (FAMILY, FAMILY, lit, FAMILY, FAMILY, len(roots)))
    print('✅ %d kernels from %s and %d of the family\'s own, %d functions in reach, %d lines of OpenCL C 1.2; %d into an arena, %d through the folds, '
          '%d kernels and %d functions through the read-only arenas%s' % (
              len(roots) - len(own), ', '.join(with_doors), len(own), len(prog.reached), text.count('\n'), len(prog.needs_arena), len(prog.needs_lanes),
              len(prog.needs_ro & ro_roots), len(prog.needs_ro - ro_roots), ', checked for gfx906 both ways' if os.path.exists(two.CLANG) else ''))
    if os.environ.get('OPENCL1_PROGRAM'):
        open(os.environ['OPENCL1_PROGRAM'], 'w').write(text)


if __name__ == '__main__':
    main()
