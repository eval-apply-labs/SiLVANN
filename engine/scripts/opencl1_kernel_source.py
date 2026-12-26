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
TILE_FLOATS = (256 * 64 + 64 * 64) // 2   # the fast GEMM's tile (`xmx_tiled`): 256 B rows and 64 A rows of 64 halves, at most
A_TILE_FLOATS = (2 * 512 * 32 + 2 * 32 * 32) // 4   # A's tile (`xmx_i8_tiled`): two planes of 512 rows and of 32 pairs, 32 bytes each, at most
WG_FLOATS = LANES_MAX + 2 * 1024          # the six products' tile (`xmx_wg`): its two planes of 1,024 words, past the folds' eighth lane
AT = FAMILY + '__zzprivate_at'
RO_AT = FAMILY + '__zzprivate_ro_at'
READ_ONLY = FAMILY.upper() + '__READ_ONLY'   # the macro a card's build defines to hand its kernels the read-only arenas
SUB_GROUPS = FAMILY.upper() + '__SUB_GROUPS'  # the macro a card's build defines where its OpenCL has Intel's sub-groups
XMX = FAMILY.upper() + '__XMX'               # the macro a card's build defines where its OpenCL has Intel's matrix engines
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
    'khronos_opencl1_base__zzpackage_a_pairs_stage': 'void khronos_opencl1_base__zzpackage_a_pairs_stage(const ushort* pairs);',
    'khronos_opencl1_base__zzpackage_a_pair': 'uint khronos_opencl1_base__zzpackage_a_pair(const ushort* pairs, uint b);',
    'khronos_opencl1_base__zzpackage_a_products_stage': 'void khronos_opencl1_base__zzpackage_a_products_stage(const ushort* pairs);',
    'khronos_opencl1_base__zzpackage_a_product': 'int khronos_opencl1_base__zzpackage_a_product(uint c, uint v);',
    'khronos_opencl1_base__zzpackage_pairs_stage': 'void khronos_opencl1_base__zzpackage_pairs_stage(const ushort* pairs);',
    'khronos_opencl1_base__zzpackage_xmx_tiled': 'void khronos_opencl1_base__zzpackage_xmx_tiled(float* sums, const uchar* b, uint row_bytes, uint b_rows, uint r0, const ushort* a, const uint* rows, uint first, uint count, uint inner, uint codes, uint sp, const ushort* levels);',
    'khronos_opencl1_base__zzpackage_words_stage': 'void khronos_opencl1_base__zzpackage_words_stage(const ushort* words);',
    'khronos_opencl1_base__zzpackage_xmx_wg': 'void khronos_opencl1_base__zzpackage_xmx_wg(float* sums, const uchar* b, uint row_bytes, uint b_rows, uint r0, const ushort* a, uint first, uint count, uint rows_all, uint inner, uint codes, const ushort* levels);',
    'nn_khronos_opencl1_base__silicon__half_to_float': 'float nn_khronos_opencl1_base__silicon__half_to_float(ushort h);',
    'nn_khronos_opencl1_base__silicon__dot2': 'float nn_khronos_opencl1_base__silicon__dot2(uint a, uint b, float c);',
    'khronos_opencl1_base__zzpackage_dot4': 'int khronos_opencl1_base__zzpackage_dot4(uint a, uint b, int c);',
    'khronos_opencl1_base__zzpackage_xmx_fast_rows': 'void khronos_opencl1_base__zzpackage_xmx_fast_rows(float* sums, const uchar* row, const ushort* a, const uint* rows, const ushort* levels, uint first, uint count, uint inner, uint codes, uint real, uint block);',
    'khronos_opencl1_base__zzpackage_xmx_fast_wide': 'void khronos_opencl1_base__zzpackage_xmx_fast_wide(float* sums, const uchar* row, const ushort* a, const ushort* levels, uint first, uint count, uint inner, uint codes, uint real, uint block);',
    'khronos_opencl1_base__zzpackage_xmx_fast_split': 'void khronos_opencl1_base__zzpackage_xmx_fast_split(float* sums, const uchar* row, const ushort* a, const uint* rows, const ushort* levels, uint first, uint count, uint inner, uint codes, uint real, uint block, uint mt);',
    'khronos_opencl1_base__zzpackage_xmx_rows': 'void khronos_opencl1_base__zzpackage_xmx_rows(int* sums, const uchar* row, const uchar* q, const ushort* pairs, uint columns, uint count, uint first, uint last, uint real);',
    'khronos_opencl1_base__zzpackage_xmx_i8_regs4': 'void khronos_opencl1_base__zzpackage_xmx_i8_regs4(int* sums, const uchar* x, const uchar* codes, uint count, uint rows, uint columns, uint p0, uint r0, const ushort* pairs);',
    'khronos_opencl1_base__zzpackage_i8_row_dot': 'int khronos_opencl1_base__zzpackage_i8_row_dot(const uchar* row, const uchar* x, uint columns);',
    'khronos_opencl1_base__zzpackage_xmx_i8_regs': 'void khronos_opencl1_base__zzpackage_xmx_i8_regs(int* sums, const uchar* x, const uchar* w, uint count, uint rows, uint columns, uint p0, uint r0);',
    'khronos_opencl1_base__zzpackage_xmx_i8_tiled': 'void khronos_opencl1_base__zzpackage_xmx_i8_tiled(int* sums, const uchar* b, uint row_bytes, uint b_rows, uint r0, const uchar* q, uint count, uint columns, uint sp, const ushort* pairs);',
    'khronos_opencl1_base__zzpackage_lanes_sum_each_int': 'int khronos_opencl1_base__zzpackage_lanes_sum_each_int(int part, uint width);',
    'khronos_opencl1_base__zzpackage_run16_sum': 'float khronos_opencl1_base__zzpackage_run16_sum(float part);',
    'khronos_opencl1_base__zzpackage_i16_stage': 'void khronos_opencl1_base__zzpackage_i16_stage(const ushort* x, uint columns, const short* table, uint mode);',
    'khronos_opencl1_base__zzpackage_i16_rows': 'void khronos_opencl1_base__zzpackage_i16_rows(float* parts, const uchar* codes, uint row_bytes, uint r0, uint rows, uint R, uint mode);',
    'khronos_opencl1_base__zzpackage_run8_sum': 'float khronos_opencl1_base__zzpackage_run8_sum(float part);',
    'khronos_opencl1_base__zzpackage_dot_halves_alone': 'float khronos_opencl1_base__zzpackage_dot_halves_alone(const ushort* a, const ushort* b, uint length);',
    'khronos_opencl1_base__zzpackage_sub_groups_sum8_int': 'void khronos_opencl1_base__zzpackage_sub_groups_sum8_int(int* sums);',
    'khronos_opencl1_base__zzpackage_a_quantise': 'uint khronos_opencl1_base__zzpackage_a_quantise(ushort h, float inverse);',
    'khronos_opencl1_base__zzpackage_a_value': 'float khronos_opencl1_base__zzpackage_a_value(int sum, float c, ushort scale, float third);',
    'khronos_opencl1_base__zzpackage_half_bits': 'uint khronos_opencl1_base__zzpackage_half_bits(float f);',
    'khronos_opencl1_base__zzpackage_half_card': 'ushort khronos_opencl1_base__zzpackage_half_card(float f);',
    'khronos_opencl1_base__zzpackage_overflow8': 'uint khronos_opencl1_base__zzpackage_overflow8(const float* sums, float scale);',
}
FOLDS = ('nn_khronos_opencl1_base__silicon__lanes_sum', 'nn_khronos_opencl1_base__silicon__lanes_max', 'nn_khronos_opencl1_base__silicon__lanes_sums', 'nn_khronos_opencl1_base__silicon__lanes_trees', 'khronos_opencl1_base__zzpackage_lanes_sum_each',
         'khronos_opencl1_base__zzpackage_lanes_hadamard', 'khronos_opencl1_base__zzpackage_levels_stage',
         'khronos_opencl1_base__zzpackage_level4', 'khronos_opencl1_base__zzpackage_level8', 'khronos_opencl1_base__zzpackage_a_pairs_stage',
         'khronos_opencl1_base__zzpackage_a_pair',
         'khronos_opencl1_base__zzpackage_a_products_stage', 'khronos_opencl1_base__zzpackage_a_product',
         'khronos_opencl1_base__zzpackage_pairs_stage', 'khronos_opencl1_base__zzpackage_words_stage', 'khronos_opencl1_base__zzpackage_xmx_rows',
         'khronos_opencl1_base__zzpackage_xmx_tiled', 'khronos_opencl1_base__zzpackage_xmx_i8_tiled', 'khronos_opencl1_base__zzpackage_xmx_i8_regs4',
         'khronos_opencl1_base__zzpackage_xmx_wg',
         'khronos_opencl1_base__zzpackage_xmx_fast_rows', 'khronos_opencl1_base__zzpackage_xmx_fast_wide',
         'khronos_opencl1_base__zzpackage_xmx_fast_split',
         'khronos_opencl1_base__zzpackage_lanes_sum_each_int', 'khronos_opencl1_base__zzpackage_run16_sum', 'khronos_opencl1_base__zzpackage_i16_stage',
         'khronos_opencl1_base__zzpackage_i16_rows',
         'khronos_opencl1_base__zzpackage_run8_sum', 'khronos_opencl1_base__zzpackage_sub_groups_sum8_int')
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
/* Eight sums over a block's runs of 16 lanes, lane `j` of each: lane `j` of the first run gets its column's eight in `sums` —
 * integers, exact, so any order is the sum (the XMX GEMM's steps dealt over its sub-groups). The block's lanes a multiple of
 * 16; its scratch eight ints a lane, which only the matrix engines' kernels have (▶ `XMX_ROWS`). */
static inline void khronos_opencl1_base__zzpackage_sub_groups_sum8_int(int* sums, __local float* zz_lanes) {
    __local int* z = (__local int*)zz_lanes;
    const uint i = (uint)get_local_id(0), n = (uint)get_local_size(0);
    vstore8(vload8(0, sums), i, z);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (i < 16u) {
        int8 all = vload8(i, z);
        for (uint k = 1u; k < n / 16u; ++k) all += vload8(i + 16u * k, z);
        vstore8(all, 0, sums);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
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
/* A float as the half an answer holds, bit 16 set where it overflowed: nn's `nn_base__half__from_float`'s bits and fault, by the
 * card's own conversion rather than nn's in software. The card rounds to nearest even as nn does; a NaN keeps nn's payload (its
 * top ten bits, the quiet bit set) by a select, and a finite float from 65,520 up, which rounds past a half's largest, is nn's
 * overflow: the infinity the card gives, and the fault. An infinity in is no fault, as nn's. `MEASURED` the same bits and faults
 * as nn's over all 2^32 floats on the Arc Pro B70 (amtl-b70-01, test/src_opencl1_half_bits.py;
 * measurements/2026-12-21_float_tile_half_wave_b70.md). */
static inline uint khronos_opencl1_base__zzpackage_half_bits(float f) {
    const uint u = as_uint(f), a = u & 0x7FFFFFFFu;
    ushort h;
    vstore_half_rte(f, 0, (half*)&h);
    const uint nan = ((u >> 16) & 0x8000u) | 0x7C00u | ((a & 0x7FFFFFu) >> 13) | 0x200u;
    return (a > 0x7F800000u ? nan : (uint)h) | (a >= 0x477FF000u && a < 0x7F800000u ? 0x10000u : 0u);
}
/* …the card's conversion alone: nn's bits where the card's NaNs are nn's, which test/src_opencl1_half_bits.py holds over all 2^32
 * floats (`MEASURED` 0 apart on the Arc Pro B70, ibid.). A select per answer beside the float tile's 64 sums costs that tile a
 * sixth (`MEASURED` ibid., 323 against 279 us at 9216 x 2560 x 512), so its epilogue takes this one (on
 * review/v3.1.0/six_float_xmx_on_merge); fastGEMMint8's keeps `half_bits`, which costs it nothing. */
static inline ushort khronos_opencl1_base__zzpackage_half_card(float f) {
    ushort h;
    vstore_half_rte(f, 0, (half*)&h);
    return h;
}
/* 1 where any of the eight `sums[m] · scale` is finite and from 65,520 up — nn's overflow — one compare of the eight at once: a
 * compare an answer beside the stores costs the float tile a sixth too (`MEASURED` ibid.), this one nothing. */
static inline uint khronos_opencl1_base__zzpackage_overflow8(const float* sums, float scale) {
#pragma OPENCL FP_CONTRACT OFF
    const uint8 a = as_uint8(vload8(0, sums) * scale) & (uint8)(0x7FFFFFFFu);
    return any(a - (uint8)(0x477FF000u) < (uint8)(0x38001000u)) ? 1u : 0u;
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
#   A's int8 levels two a byte of codes (`pairs`, 256 halfwords) are held there the same way for the XMX GEMM (`pairs_stage`,
#   read by `xmx_rows`), its levels region unused by it.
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
    'static inline void khronos_opencl1_base__zzpackage_a_pairs_stage(const __global ushort* pairs, __local float* zz_lanes) {\n'
    '    __local ushort* held = (__local ushort*)(zz_lanes - %(levels)du);\n'
    '    for (uint e = (uint)get_local_id(0); e < 256u; e += (uint)get_local_size(0)) held[e] = pairs[e];\n'
    '    barrier(CLK_LOCAL_MEM_FENCE);\n}\n'
    'static inline uint khronos_opencl1_base__zzpackage_a_pair(const __global ushort* pairs, uint b, __local float* zz_lanes) {\n'
    '    return (uint)((const __local ushort*)(zz_lanes - %(levels)du))[b];\n}\n'
    'static inline void khronos_opencl1_base__zzpackage_pairs_stage(const __global ushort* pairs, __local float* zz_lanes) {\n'
    '    __local ushort* held = (__local ushort*)(zz_lanes - %(levels)du);\n'
    '    for (uint e = (uint)get_local_id(0); e < 256u; e += (uint)get_local_size(0)) held[e] = pairs[e];\n'
    '    barrier(CLK_LOCAL_MEM_FENCE);\n}\n'
    'static inline void khronos_opencl1_base__zzpackage_words_stage(const __global ushort* words, __local float* zz_lanes) {\n'
    '    __local ushort* held = (__local ushort*)(zz_lanes - %(levels)du);\n'
    '    for (uint e = (uint)get_local_id(0); e < 512u; e += (uint)get_local_size(0)) held[e] = words[e];\n'
    '    barrier(CLK_LOCAL_MEM_FENCE);\n}\n'
    '#else\n#define %(scratch)s %(lanes)d\n#define %(fold)s 0u\n'
    'static inline void khronos_opencl1_base__zzpackage_levels_stage(const __global float* table, __local float* zz_lanes) { }\n'
    'static inline float khronos_opencl1_base__zzpackage_level4(const __global float* table, uint e, __local float* zz_lanes) {\n'
    '    return table[256u + e];\n}\n'
    'static inline float khronos_opencl1_base__zzpackage_level8(const __global float* table, uint e, __local float* zz_lanes) {\n'
    '    return table[e];\n}\n'
    'static inline void khronos_opencl1_base__zzpackage_a_pairs_stage(const __global ushort* pairs, __local float* zz_lanes) { }\n'
    'static inline uint khronos_opencl1_base__zzpackage_a_pair(const __global ushort* pairs, uint b, __local float* zz_lanes) {\n'
    '    return (uint)pairs[b];\n}\n'
    'static inline void khronos_opencl1_base__zzpackage_pairs_stage(const __global ushort* pairs, __local float* zz_lanes) { }\n'
    'static inline void khronos_opencl1_base__zzpackage_words_stage(const __global ushort* words, __local float* zz_lanes) { }\n'
    '#endif\n' % {'held': LEVELS_HELD, 'scratch': SCRATCH, 'fold': FOLD_AT, 'both': LANES_MAX + LEVELS, 'lanes': LANES_MAX,
                   'levels': LEVELS, 'eight': LEVELS - 16})
# ⭐ THE RUNS' FOLDS BY INTEL'S SUB-GROUP SHUFFLES, written after the preprocessing as `dot4` is (▶ below), so their `#ifdef` is
#   the card build's: inside `DEFINITIONS` the generator's own preprocessing resolved it, and the program held the shared
#   memory's fold alone (`MEASURED` on the Arc Pro B70, measurements/2026-12-20_intel_gemv_tune_b70.md: no
#   `intel_sub_group_shuffle` in the program built from 14311c18c)
SUB_GROUPS_DEFINITION = r'''

/* ⭐ A AT 4 BITS BY A PRODUCT TABLE (an arm of the A/B, internal: `SILVANN_OPENCL1_A_X_ONCE=a`, ▶ doors.cuh) — the block's shared
 * memory past the folds' scratch holds every product of a 4-bit level and an int8 `x`, `level[c] · v` an int16 at `(c << 8) | v`
 * (4,096 of them, 8 KB), the levels read from the pairs table (a byte `c` under 16 its level in the low byte). Exact integers:
 * a row's sum the same int32 as the dot's. Every lane of the block reaches the barrier. */
static inline void khronos_opencl1_base__zzpackage_a_products_stage(const __global ushort* pairs, __local float* zz_lanes) {
    __local short* tb = (__local short*)(zz_lanes + 256u);
    for (uint e = (uint)get_local_id(0); e < 4096u; e += (uint)get_local_size(0))
        tb[e] = (short)((int)(char)(pairs[e >> 8] & 0xFFu) * (int)(char)(e & 0xFFu));
    barrier(CLK_LOCAL_MEM_FENCE);
}
static inline int khronos_opencl1_base__zzpackage_a_product(uint c, uint v, __local float* zz_lanes) {
    return (int)((const __local short*)(zz_lanes + 256u))[(c << 8) | v];
}

/* ⭐ 8-BIT CODES AGAINST AN int8 `x` IN INTEGERS (an experiment, internal: `SILVANN_OPENCL1_GEMV_INT16`, ▶ doors.cuh) — the
 * block's shared memory past the folds' scratch holds `x` quantised a block of 32 columns at a time (nn's rounding, the
 * block's scale `max |x| / 127`), the blocks' scales, and the levels on one int16 grid (`round(level · 32767)`, made on the
 * host): `mode` 1 a level an int16, `mode` 2 the same split into a signed high byte (bits 8 – 15) and an unsigned low byte
 * (bits 0 – 7). A block's 32 products an int32 — exact, so the two modes the same integer — then that integer times the
 * block's scale onto the lane's float partial, the blocks in the row's order. */
static inline void khronos_opencl1_base__zzpackage_i16_stage(const __global ushort* x, uint columns, const __global short* table, uint mode,
                                                             __local float* zz_lanes) {
    __local char* x8 = (__local char*)(zz_lanes + 256u);
    __local float* sc = zz_lanes + 256u + 2304u;
    __local int* tb = (__local int*)(zz_lanes + 256u + 2304u + 288u);
    const uint lid = (uint)get_local_id(0), n = (uint)get_local_size(0);
    for (uint b = lid; b < columns / 32u; b += n) {
        float mx = 0.0f;
        for (uint i = 0u; i < 32u; ++i) { const float v = fabs(vload_half(32u * b + i, (const __global half*)x)); mx = v > mx ? v : mx; }
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            const float t = vload_half(32u * b + i, (const __global half*)x) * inv;
            x8[32u * b + i] = (char)(t >= 0.0f ? (int)(t + 0.5f) : -(int)(-t + 0.5f));
        }
        sc[b] = mx / 127.0f;
    }
    for (uint e = lid; e < 256u; e += n) tb[e] = (int)table[e];
    barrier(CLK_LOCAL_MEM_FENCE);
}
static inline void khronos_opencl1_base__zzpackage_i16_rows(float* parts, const __global uchar* codes, uint row_bytes, uint r0, uint rows, uint R, uint mode,
                                                            __local float* zz_lanes) {
    const __local char* x8 = (const __local char*)(zz_lanes + 256u);
    const __local float* sc = zz_lanes + 256u + 2304u;
    const __local int* tb = (const __local int*)(zz_lanes + 256u + 2304u + 288u);
    const uint j = (uint)get_local_id(0) % 16u;
    for (uint k = 0u; k < R; ++k) {
        const __global uchar* row = codes + (ulong)(r0 + k < rows ? r0 + k : rows - 1u) * row_bytes;
        float part = 0.0f;
        for (uint base = 0u; base < row_bytes; base += 256u) {
            const uint at = base + 16u * j;
            const uint4 c = vload4(0, (const __global uint*)(row + at));
            const uint4 xw = vload4(0, (const __local uint*)(x8 + at));
            int acc = 0;
            const uint cw[4] = { c.s0, c.s1, c.s2, c.s3 }, qw[4] = { xw.s0, xw.s1, xw.s2, xw.s3 };
            for (uint q = 0u; q < 4u; ++q) {
                const int l0 = tb[cw[q] & 0xFFu], l1 = tb[(cw[q] >> 8) & 0xFFu], l2 = tb[(cw[q] >> 16) & 0xFFu], l3 = tb[cw[q] >> 24];
                if (mode == 1u) {
                    acc += l0 * (int)(char)(qw[q] & 0xFFu) + l1 * (int)(char)((qw[q] >> 8) & 0xFFu)
                         + l2 * (int)(char)((qw[q] >> 16) & 0xFFu) + l3 * (int)(char)(qw[q] >> 24);
                } else {
#ifdef cl_khr_integer_dot_product
                    const uint hi = ((uint)(l0 >> 8) & 0xFFu) | (((uint)(l1 >> 8) & 0xFFu) << 8) | (((uint)(l2 >> 8) & 0xFFu) << 16) | ((uint)(l3 >> 8) << 24);
                    const uint lo = ((uint)l0 & 0xFFu) | (((uint)l1 & 0xFFu) << 8) | (((uint)l2 & 0xFFu) << 16) | (((uint)l3 & 0xFFu) << 24);
                    acc += 256 * dot_4x8packed_ss_int(hi, qw[q]) + dot_4x8packed_us_int(lo, qw[q]);
#else
                    acc += l0 * (int)(char)(qw[q] & 0xFFu) + l1 * (int)(char)((qw[q] >> 8) & 0xFFu)
                         + l2 * (int)(char)((qw[q] >> 16) & 0xFFu) + l3 * (int)(char)(qw[q] >> 24);
#endif
                }
            }
#ifdef KHRONOS_OPENCL1_BASE__SUB_GROUPS
            const int block = acc + intel_sub_group_shuffle_xor(acc, 1u);
#else
            const int block = acc;
#endif
            if ((j & 1u) == 0u) part = part + (float)block * sc[at / 32u];
        }
        parts[k] = part;
    }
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
'''
# ⭐ fastGEMMint8's tile (NN-314, ▶ overrides/kernels.cuh's `fast_int8`): registers alone, no shared memory — written after the
#   preprocessing as `XMX_DEFINITION` is, so its `#ifdef`s are the card build's
I8_DEFINITION = r'''

/* ⭐ fastGEMMint8's PRODUCTS (NN-314): a sub-group's `KHRONOS_OPENCL1_BASE__I8_MT · 8` rows of `x` (the pairs' tqint8 rows from
 * `p0`, `count` of them, `columns` bytes each) against `KHRONOS_OPENCL1_BASE__I8_NT · 16` rows of `w` (the int8 levels from `r0`,
 * `rows` of them), in int32 registers: each step of 32 columns `x` by Intel's 2D block reads (a read 8 rows of 16 two-byte
 * elements, lane `n` row `m`'s bytes `2n`, `2n + 1`) and `w` by the transposed reads (16 rows of 8 words, lane `n` row `n`'s 32
 * bytes), then one `intel_sub_group_i8_i8_matrix_mad_k32` a pair of tiles. A row past `count` or `rows` reads as zeros (the
 * block reads' rule; the lanes' own loads test it). Every product and sum an integer, exact, so any order is the sum.
 * `sums[(i · NT + j) · 8 + m]` x row `p0 + 8i + m` against w row `r0 + 16j + n`. Built without the matrix engines it writes
 * zeros: no door launches its kernels. */
#define KHRONOS_OPENCL1_BASE__I8_MT %(mt)d
#define KHRONOS_OPENCL1_BASE__I8_NT %(nt)d
#define KHRONOS_OPENCL1_BASE__I8_SGM %(sgm)d
#define KHRONOS_OPENCL1_BASE__I8_SGN %(sgn)d
/* a byte of tq4 codes as its two int8 levels, the low nibble's the low byte: A's pairs table, held in the block's shared memory
 * where the build holds the levels (▶ `pairs_stage`) */
#ifdef KHRONOS_OPENCL1_BASE__LEVELS_HELD
#define KHRONOS_OPENCL1_BASE__I8_PAIR(b) ((uint)((const __local ushort*)(zz_lanes - %(levels)du))[(b)])
#else
#define KHRONOS_OPENCL1_BASE__I8_PAIR(b) ((uint)pairs[(b)])
#endif
static inline void khronos_opencl1_base__zzpackage_xmx_i8_regs(int* sums, const __global uchar* x, const __global uchar* w, uint count, uint rows,
                                                               uint columns, uint p0, uint r0) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint n = (uint)get_sub_group_local_id();
    int8 acc[KHRONOS_OPENCL1_BASE__I8_MT][KHRONOS_OPENCL1_BASE__I8_NT];
    __attribute__((opencl_unroll_hint)) for (uint i = 0u; i < KHRONOS_OPENCL1_BASE__I8_MT; ++i)
        __attribute__((opencl_unroll_hint)) for (uint j = 0u; j < KHRONOS_OPENCL1_BASE__I8_NT; ++j) acc[i][j] = (int8)(0);
    for (uint k0 = 0u; k0 < columns; k0 += 32u) {
        short8 a[KHRONOS_OPENCL1_BASE__I8_MT];
        int8 b[KHRONOS_OPENCL1_BASE__I8_NT];
        __attribute__((opencl_unroll_hint)) for (uint i = 0u; i < KHRONOS_OPENCL1_BASE__I8_MT; ++i) {
#ifdef KHRONOS_OPENCL1_BASE__BLOCK2D
            ushort t[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)x, (int)columns, (int)count, (int)columns, (int2)((int)(k0 / 2u), (int)(p0 + 8u * i)), t);
            a[i] = as_short8(vload8(0, t));
#else
            short v[8];
            for (uint m = 0u; m < 8u; ++m)
                v[m] = p0 + 8u * i + m < count ? as_short(vload2(0, x + (ulong)(p0 + 8u * i + m) * columns + k0 + 2u * n)) : (short)0;
            a[i] = vload8(0, v);
#endif
        }
        __attribute__((opencl_unroll_hint)) for (uint j = 0u; j < KHRONOS_OPENCL1_BASE__I8_NT; ++j) {
#ifdef KHRONOS_OPENCL1_BASE__BLOCK2D
            uint t[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)w, (int)columns, (int)rows, (int)columns, (int2)((int)(k0 / 4u), (int)(r0 + 16u * j)), t);
            b[j] = as_int8(vload8(0, t));
#else
            const uint r = r0 + 16u * j + n;
            b[j] = r < rows ? as_int8(vload8(0, (const __global uint*)(w + (ulong)r * columns + k0))) : (int8)(0);
#endif
        }
        __attribute__((opencl_unroll_hint)) for (uint i = 0u; i < KHRONOS_OPENCL1_BASE__I8_MT; ++i)
            __attribute__((opencl_unroll_hint)) for (uint j = 0u; j < KHRONOS_OPENCL1_BASE__I8_NT; ++j)
                acc[i][j] = intel_sub_group_i8_i8_matrix_mad_k32(a[i], b[j], acc[i][j]);
    }
    __attribute__((opencl_unroll_hint)) for (uint i = 0u; i < KHRONOS_OPENCL1_BASE__I8_MT; ++i)
        __attribute__((opencl_unroll_hint)) for (uint j = 0u; j < KHRONOS_OPENCL1_BASE__I8_NT; ++j) vstore8(acc[i][j], i * KHRONOS_OPENCL1_BASE__I8_NT + j, sums);
#else
    for (uint k = 0u; k < 8u * KHRONOS_OPENCL1_BASE__I8_MT * KHRONOS_OPENCL1_BASE__I8_NT; ++k) sums[k] = 0;
#endif
}
/* fastGEMVint8's row (NN-314, ▶ kernels.cuh's `fast_int8_gemv`): a sub-group's dot of one row of int8 levels against `x`'s tqint8
 * bytes, `columns` of each (whole 16s, both on sixteen bytes) — lane `n` the sixteen bytes at `16n`, `16n + 256`, …, four-byte
 * dots, then the sub-group's lanes added by shuffles; integers, exact in any order, so every lane holds the row's sum. */
static inline int khronos_opencl1_base__zzpackage_i8_row_dot(const __global uchar* row, const __global uchar* x, uint columns) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint n = (uint)get_sub_group_local_id();
    int acc = 0;
    for (uint c = 16u * n; c < columns; c += 256u) {
        const uint4 a = vload4(0, (const __global uint*)(row + c)), b = vload4(0, (const __global uint*)(x + c));
        acc = khronos_opencl1_base__zzpackage_dot4(a.s0, b.s0, acc);
        acc = khronos_opencl1_base__zzpackage_dot4(a.s1, b.s1, acc);
        acc = khronos_opencl1_base__zzpackage_dot4(a.s2, b.s2, acc);
        acc = khronos_opencl1_base__zzpackage_dot4(a.s3, b.s3, acc);
    }
    acc += intel_sub_group_shuffle_xor(acc, 8u);
    acc += intel_sub_group_shuffle_xor(acc, 4u);
    acc += intel_sub_group_shuffle_xor(acc, 2u);
    acc += intel_sub_group_shuffle_xor(acc, 1u);
    return acc;
#else
    return 0;
#endif
}
/* …and against tq4 codes expanded on chip (NN-314: the codes stay 4 bits in memory), ONCE a step for the work-group (the
 * Precision's t8q): each step of 32 columns every lane of the block turns 16 codes of the block's weight rows (from `rg0`, the
 * band's first) into int8 levels through `pairs` (held in the block's shared memory where the build holds the levels, ▶
 * `pairs_stage`), the low nibble the first, into a plane of the block's shared memory past the folds' (`I8_TILE`) laid as the
 * DPAS's B wants them — dword `i` of a 16-row block's lane `n` at `16 i + n` — and each sub-group reads its B from there by
 * block reads, as the 8-bit tile reads its levels. Two planes in turn, one barrier a step that every lane of the block reaches.
 * The columns whole 64s. */
static inline void khronos_opencl1_base__zzpackage_xmx_i8_regs4(int* sums, const __global uchar* x, const __global uchar* codes, uint count, uint rows,
                                                                uint columns, uint p0, uint r0, const __global ushort* pairs, __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint lid = (uint)get_local_id(0), lanes = (uint)get_local_size(0), s = lid / 16u, row_bytes = columns / 2u;
    const uint RW = 16u * KHRONOS_OPENCL1_BASE__I8_NT * KHRONOS_OPENCL1_BASE__I8_SGN;
    const uint rg0 = r0 - (s / KHRONOS_OPENCL1_BASE__I8_SGM) * 16u * KHRONOS_OPENCL1_BASE__I8_NT, blk0 = (r0 - rg0) / 16u;
    __local uint* planes = (__local uint*)(zz_lanes + %(tile_at)du);
    int8 acc[KHRONOS_OPENCL1_BASE__I8_MT][KHRONOS_OPENCL1_BASE__I8_NT];
    __attribute__((opencl_unroll_hint)) for (uint i = 0u; i < KHRONOS_OPENCL1_BASE__I8_MT; ++i)
        __attribute__((opencl_unroll_hint)) for (uint j = 0u; j < KHRONOS_OPENCL1_BASE__I8_NT; ++j) acc[i][j] = (int8)(0);
    for (uint k0 = 0u, buf = 0u; k0 < columns; k0 += 32u, buf ^= 1u) {
        __local uint* pl = planes + buf * RW * 8u;
        for (uint e = lid; e < 2u * RW; e += lanes) {
            const uint row = e / 2u, h = e %% 2u, g = rg0 + row;
            const uint2 c = g < rows ? vload2(0, (const __global uint*)(codes + (ulong)g * row_bytes + k0 / 2u + 8u * h)) : (uint2)(0u);
            __local uint* d = pl + (row / 16u) * 128u + (row %% 16u) + 64u * h;
            d[0] = KHRONOS_OPENCL1_BASE__I8_PAIR(c.s0 & 0xFFu) | (KHRONOS_OPENCL1_BASE__I8_PAIR((c.s0 >> 8) & 0xFFu) << 16);
            d[16] = KHRONOS_OPENCL1_BASE__I8_PAIR((c.s0 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__I8_PAIR(c.s0 >> 24) << 16);
            d[32] = KHRONOS_OPENCL1_BASE__I8_PAIR(c.s1 & 0xFFu) | (KHRONOS_OPENCL1_BASE__I8_PAIR((c.s1 >> 8) & 0xFFu) << 16);
            d[48] = KHRONOS_OPENCL1_BASE__I8_PAIR((c.s1 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__I8_PAIR(c.s1 >> 24) << 16);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        short8 a[KHRONOS_OPENCL1_BASE__I8_MT];
        int8 b[KHRONOS_OPENCL1_BASE__I8_NT];
        __attribute__((opencl_unroll_hint)) for (uint i = 0u; i < KHRONOS_OPENCL1_BASE__I8_MT; ++i) {
#ifdef KHRONOS_OPENCL1_BASE__BLOCK2D
            ushort t[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)x, (int)columns, (int)count, (int)columns, (int2)((int)(k0 / 2u), (int)(p0 + 8u * i)), t);
            a[i] = as_short8(vload8(0, t));
#else
            const uint n = lid %% 16u;
            short v[8];
            for (uint m = 0u; m < 8u; ++m)
                v[m] = p0 + 8u * i + m < count ? as_short(vload2(0, x + (ulong)(p0 + 8u * i + m) * columns + k0 + 2u * n)) : (short)0;
            a[i] = vload8(0, v);
#endif
        }
        __attribute__((opencl_unroll_hint)) for (uint j = 0u; j < KHRONOS_OPENCL1_BASE__I8_NT; ++j)
            b[j] = as_int8(intel_sub_group_block_read8(pl + (blk0 + j) * 128u));
        __attribute__((opencl_unroll_hint)) for (uint i = 0u; i < KHRONOS_OPENCL1_BASE__I8_MT; ++i)
            __attribute__((opencl_unroll_hint)) for (uint j = 0u; j < KHRONOS_OPENCL1_BASE__I8_NT; ++j)
                acc[i][j] = intel_sub_group_i8_i8_matrix_mad_k32(a[i], b[j], acc[i][j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);                             /* the planes free before the block's next tile turns its first step */
    __attribute__((opencl_unroll_hint)) for (uint i = 0u; i < KHRONOS_OPENCL1_BASE__I8_MT; ++i)
        __attribute__((opencl_unroll_hint)) for (uint j = 0u; j < KHRONOS_OPENCL1_BASE__I8_NT; ++j) vstore8(acc[i][j], i * KHRONOS_OPENCL1_BASE__I8_NT + j, sums);
#else
    for (uint k = 0u; k < 8u * KHRONOS_OPENCL1_BASE__I8_MT * KHRONOS_OPENCL1_BASE__I8_NT; ++k) sums[k] = 0;
#endif
}
'''
# ⭐ NN-272's `dot4`, written after the preprocessing as the read-only arenas' are, so its `#ifdef` is the card build's
#   (▶ khronos_opencl1_base/nn.cuh, which defines `KHRONOS_OPENCL1_BASE__DP4A` for a card with `dp4a`)
DOT4_DEFINITION = r'''
/* Four int8 products and `c`: `dp4a` where the card has it (an NVIDIA card from compute capability 6.1, the build defining
 * `KHRONOS_OPENCL1_BASE__DP4A`, ▶ nn.cuh), `cl_khr_integer_dot_product`'s where the card names it (`KHRONOS_OPENCL1_BASE__INTEGER_DOT`),
 * four byte products otherwise — the same integer. */
static inline int khronos_opencl1_base__zzpackage_dot4(uint a, uint b, int c) {
#ifdef KHRONOS_OPENCL1_BASE__DP4A
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#elif defined(KHRONOS_OPENCL1_BASE__INTEGER_DOT)
    return c + dot_4x8packed_ss_int(a, b);
#else
    return c + (int)(char)(a & 0xFFu) * (int)(char)(b & 0xFFu) + (int)(char)((a >> 8) & 0xFFu) * (int)(char)((b >> 8) & 0xFFu)
             + (int)(char)((a >> 16) & 0xFFu) * (int)(char)((b >> 16) & 0xFFu) + (int)(char)(a >> 24) * (int)(char)(b >> 24);
#endif
}
'''
# ⭐ NN-272's A ON INTEL'S MATRIX ENGINES, written after the preprocessing as `dot4` is, so its `#ifdef` is the card build's (▶
#   khronos_opencl1_base/nn.cuh, which defines `KHRONOS_OPENCL1_BASE__XMX` for a card whose OpenCL reports
#   `cl_intel_subgroup_matrix_multiply_accumulate`). Its arrays are the calling lane's own, so the parser's prototype names no space.
XMX_DEFINITION = r'''
/* A lane's 32 int8 levels of a step of its row's codes, four a word, the low byte the first: a byte's two through `pairs`
 * (held in the block's shared memory where the build holds the levels, ▶ `pairs_stage`). */
#ifdef KHRONOS_OPENCL1_BASE__LEVELS_HELD
#define KHRONOS_OPENCL1_BASE__XMX_PAIR(b) ((uint)((const __local ushort*)(zz_lanes - %(levels)du))[(b)])
#else
#define KHRONOS_OPENCL1_BASE__XMX_PAIR(b) ((uint)pairs[(b)])
#endif
/* The XMX GEMM's products (▶ kernels.cuh): a sub-group of 16 lanes, lane `n` a weight row's codes `row` (none where `real`
 * is 0) against the `count` pairs (at most 32) whose int8 values are rows of `columns` from `q`, over the steps of 32
 * columns `first` to `last`; `sums[8t + m]` the integer `Σ_k A[m][k] · B[k][n]` of tile `t`'s pair `m` — lane `n` handing
 * the engine row `m`'s bytes `2n`, `2n + 1` and its row's 32 levels, `intel_sub_group_i8_i8_matrix_mad_k32` an 8 x 32 tile
 * of int8 by a 32 x 16 one onto int32, every product and sum an integer, exact (`MEASURED` amtl-b70-01, Arc Pro B70,
 * against numpy's int64 product: measurements/2026-12-19_arc_xmx_gemm_b70.md). Its accumulators are the lane's registers
 * through the steps, written to `sums` once. Built without the extension it writes zeros: no door launches its kernels
 * on such a card. */
static inline void khronos_opencl1_base__zzpackage_xmx_rows(int* sums, const __global uchar* row, const __global uchar* q, const __global ushort* pairs,
                                                            uint columns, uint count, uint first, uint last, uint real, __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint n = (uint)get_local_id(0) %% 16u;
    int8 acc0 = (int8)(0), acc1 = (int8)(0), acc2 = (int8)(0), acc3 = (int8)(0);
    const __global uchar* qn = q + 2u * n;
    for (uint st = first; st < last; ++st) {
        uint4 cw = (uint4)(0u);
        if (real) cw = vload4(0, (const __global uint*)(row + 16u * st));
        const int8 w = (int8)((int)(KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s0 & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s0 >> 8) & 0xFFu) << 16)),
                              (int)(KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s0 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s0 >> 24) << 16)),
                              (int)(KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s1 & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s1 >> 8) & 0xFFu) << 16)),
                              (int)(KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s1 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s1 >> 24) << 16)),
                              (int)(KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s2 & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s2 >> 8) & 0xFFu) << 16)),
                              (int)(KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s2 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s2 >> 24) << 16)),
                              (int)(KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s3 & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s3 >> 8) & 0xFFu) << 16)),
                              (int)(KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s3 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s3 >> 24) << 16)));
        const __global uchar* qs = qn + 32u * st;
        short x[8];
        for (uint m = 0u; m < 8u; ++m) x[m] = m < count ? *(const __global short*)(qs + m * columns) : (short)0;
        acc0 = intel_sub_group_i8_i8_matrix_mad_k32((short8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]), w, acc0);
        if (count > 8u) {
            for (uint m = 0u; m < 8u; ++m) x[m] = 8u + m < count ? *(const __global short*)(qs + (8u + m) * columns) : (short)0;
            acc1 = intel_sub_group_i8_i8_matrix_mad_k32((short8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]), w, acc1);
        }
        if (count > 16u) {
            for (uint m = 0u; m < 8u; ++m) x[m] = 16u + m < count ? *(const __global short*)(qs + (16u + m) * columns) : (short)0;
            acc2 = intel_sub_group_i8_i8_matrix_mad_k32((short8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]), w, acc2);
        }
        if (count > 24u) {
            for (uint m = 0u; m < 8u; ++m) x[m] = 24u + m < count ? *(const __global short*)(qs + (24u + m) * columns) : (short)0;
            acc3 = intel_sub_group_i8_i8_matrix_mad_k32((short8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]), w, acc3);
        }
    }
    vstore8(acc0, 0, sums); vstore8(acc1, 1, sums); vstore8(acc2, 2, sums); vstore8(acc3, 3, sums);
#else
    for (uint k = 0u; k < 32u; ++k) sums[k] = 0;
#endif
}

/* ⭐ A's PRODUCTS A WORK-GROUP'S TILE AT A TIME (the fast GEMM's tiling, review/v3.0.3/fast_gemm_tiling): the block's 16
 * sub-groups one tile of `32 · 16 / sp` weight rows (from `r0`, `b_rows` of them real) by `32 · sp` pairs (`count` real, their
 * int8 rows from `q`, `columns` apart). A step of 64 columns at a time the block stages its rows' codes turned into int8 levels
 * (through `pairs`, held, ▶ `pairs_stage`) and its pairs' int8 values in the block's shared memory, as planes a block read hands
 * a fragment from; each sub-group then runs its 32 rows by 32 pairs, two steps of 32 columns, 2 x 4 of
 * `intel_sub_group_i8_i8_matrix_mad_k32` a step. Every product and sum an integer, exact, so the same int32 as `xmx_rows`'s.
 * `sums[(4 · nt + mt) · 8 + m]` row `r0 + 32 · (s mod (16 / sp)) + 16 · nt + n`, pair `32 · (s / (16 / sp)) + 8 · mt + m`. */
static inline void khronos_opencl1_base__zzpackage_xmx_i8_tiled(int* sums, const __global uchar* b, uint row_bytes, uint b_rows, uint r0,
                                                                const __global uchar* q, uint count, uint columns, uint sp, const __global ushort* pairs,
                                                                __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint lid = (uint)get_local_id(0), n = lid %% 16u, s = lid / 16u, sr = 16u / sp, RW = 32u * sr, PW = 32u * sp;
    const uint srow = s %% sr, spos = s / sr;
    __local uint* bs = (__local uint*)(zz_lanes + %(tile_at)du);
    __local uint* as = bs + 16u * RW;
    int8 c00 = (int8)(0), c01 = (int8)(0), c02 = (int8)(0), c03 = (int8)(0), c10 = (int8)(0), c11 = (int8)(0), c12 = (int8)(0), c13 = (int8)(0);
    for (uint k0 = 0u; k0 < columns; k0 += 64u) {
        for (uint e = lid; e < 2u * RW; e += 256u) {
            const uint r = e / 2u, h = e %% 2u, g = r0 + r;
            uint4 cw = (uint4)(0u);
            if (g < b_rows) cw = vload4(0, (const __global uint*)(b + (ulong)g * row_bytes + (k0 + 32u * h) / 2u));
            /* plane `h`: 16 rows a group, a row's 8 words its column — `block_read8` hands lane `n` row `n`'s 32 levels */
            __local uint* bp = bs + h * (8u * RW) + (r / 16u) * 128u + (r %% 16u);
            bp[0] = KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s0 & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s0 >> 8) & 0xFFu) << 16);
            bp[16] = KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s0 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s0 >> 24) << 16);
            bp[32] = KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s1 & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s1 >> 8) & 0xFFu) << 16);
            bp[48] = KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s1 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s1 >> 24) << 16);
            bp[64] = KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s2 & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s2 >> 8) & 0xFFu) << 16);
            bp[80] = KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s2 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s2 >> 24) << 16);
            bp[96] = KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s3 & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s3 >> 8) & 0xFFu) << 16);
            bp[112] = KHRONOS_OPENCL1_BASE__XMX_PAIR((cw.s3 >> 16) & 0xFFu) | (KHRONOS_OPENCL1_BASE__XMX_PAIR(cw.s3 >> 24) << 16);
        }
        for (uint e = lid; e < 2u * PW; e += 256u) {
            const uint p = e / 2u, h = e %% 2u;
            uint8 v = (uint8)(0u);
            if (p < count) v = vload8(0, (const __global uint*)(q + (ulong)p * columns + k0 + 32u * h));
            /* plane `h`: a pair's 32 values after the last's — `block_read_us8` hands lane `n` eight pairs' values `2n`, `2n + 1` */
            vstore8(v, 0, as + h * (8u * PW) + 8u * p);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint h = 0u; h < 2u; ++h) {
            const __local uint* bp = bs + h * (8u * RW) + (2u * srow) * 128u;
            const int8 b0 = as_int8(intel_sub_group_block_read8(bp));
            const int8 b1 = as_int8(intel_sub_group_block_read8(bp + 128u));
            const __local ushort* ap = (const __local ushort*)(as + h * (8u * PW)) + 16u * (32u * spos);
            const short8 a0 = as_short8(intel_sub_group_block_read_us8(ap));
            const short8 a1 = as_short8(intel_sub_group_block_read_us8(ap + 128u));
            const short8 a2 = as_short8(intel_sub_group_block_read_us8(ap + 256u));
            const short8 a3 = as_short8(intel_sub_group_block_read_us8(ap + 384u));
            c00 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b0, c00); c01 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b0, c01);
            c02 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b0, c02); c03 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b0, c03);
            c10 = intel_sub_group_i8_i8_matrix_mad_k32(a0, b1, c10); c11 = intel_sub_group_i8_i8_matrix_mad_k32(a1, b1, c11);
            c12 = intel_sub_group_i8_i8_matrix_mad_k32(a2, b1, c12); c13 = intel_sub_group_i8_i8_matrix_mad_k32(a3, b1, c13);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    vstore8(c00, 0, sums); vstore8(c01, 1, sums); vstore8(c02, 2, sums); vstore8(c03, 3, sums);
    vstore8(c10, 4, sums); vstore8(c11, 5, sums); vstore8(c12, 6, sums); vstore8(c13, 7, sums);
#else
    for (uint k = 0u; k < 64u; ++k) sums[k] = 0;
#endif
}
#undef KHRONOS_OPENCL1_BASE__XMX_PAIR
/* The fast GEMM's products (NN-311, ▶ kernels.cuh): a sub-group of 16 lanes, lane `n` one row of the B side — a weight row's
 * 8-bit codes (`codes` 8), their levels the halves of `levels`, or its 4-bit codes (`codes` 4), a byte's two levels a word of
 * `levels` (each held in the block's shared memory where the build holds the levels, ▶ `pairs_stage`, `words_stage`), or a
 * row of halves (`codes` 0); none where `real` is 0 — against the A side's `count` rows (at
 * most 32) from `first`: the pairs' rows of `a` that `rows` names (`codes` 1), or `a`'s own rows (`codes` 0), each `inner`
 * halves. Each 16 columns a step: `intel_sub_group_f16_f16_matrix_mad_k16`, an 8 x 16 tile of halves by a 16 x 16 one onto
 * 8 x 16 floats, lane `n` handing row `m`'s element `n` and its own row's 16 halves two a word; `sums[8t + m]` tile `t`'s
 * row `m` against the lane's row, summed in the engine's fp32 and its order — the A side's rows read a step at a time by the
 * sub-group's block reads where `block` (every row on sixteen bytes: `MEASURED` the 4B's gate or up, 9216 x 2560 x 163, 1,934
 * us a call with a lane's own loads, 445 with them, `micro_tile.py`), a lane's own loads otherwise — the steps in the columns' order, the
 * accumulators the lane's registers through them, so the same call gives the same bits (`MEASURED` amtl-b70-01, a 16-term
 * product of small integers exact and of random halves within 0.42 · 2^-23 of Σ|a · b|:
 * measurements/2026-12-19_fast_gemm_b70.md). Built without the extension it writes zeros: no door launches its kernels. */
#ifdef KHRONOS_OPENCL1_BASE__LEVELS_HELD
#define KHRONOS_OPENCL1_BASE__FAST_LEVEL(b) ((uint)((const __local ushort*)(zz_lanes - %(levels)du))[(b)])
#define KHRONOS_OPENCL1_BASE__FAST_WORD(b) (((const __local uint*)(zz_lanes - %(levels)du))[(b)])
#else
#define KHRONOS_OPENCL1_BASE__FAST_LEVEL(b) ((uint)levels[(b)])
#define KHRONOS_OPENCL1_BASE__FAST_WORD(b) (((const __global uint*)levels)[(b)])
#endif
#define KHRONOS_OPENCL1_BASE__FAST_PAIR(word) (KHRONOS_OPENCL1_BASE__FAST_LEVEL((word) & 0xFFu) | (KHRONOS_OPENCL1_BASE__FAST_LEVEL(((word) >> 8) & 0xFFu) << 16))
#define KHRONOS_OPENCL1_BASE__FAST_TILE(T, ACC) \
    if (count > 8u * (T)) { \
        short x[8]; \
        for (uint m = 0u; m < 8u; ++m) \
            x[m] = 8u * (T) + m >= count ? (short)0 \
                 : (block & 1u) ? (short)intel_sub_group_block_read_us(a + at[8u * (T) + m] + k0) : (short)a[at[8u * (T) + m] + k0 + n]; \
        if (block & 2u) { \
            for (uint m = 0u; m < 8u; ++m) x[m] = (short)khronos_opencl1_base__zzpackage_brain((ushort)x[m]); \
            ACC = intel_sub_group_bf16_bf16_matrix_mad_k16((short8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]), w, ACC); \
        } else { \
            ACC = intel_sub_group_f16_f16_matrix_mad_k16((short8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]), w, ACC); \
        } \
    }
/* A half as a bf16, rounded to nearest, ties to even: the fast GEMM's `x` where its doors run on bf16 */
static inline ushort khronos_opencl1_base__zzpackage_brain(ushort h) {
    const uint u = as_uint(vload_half(0, (const half*)&h));
    return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static inline void khronos_opencl1_base__zzpackage_xmx_fast_rows(float* sums, const __global uchar* row, const __global ushort* a, const __global uint* rows,
                                                                 const __global ushort* levels, uint first, uint count, uint inner, uint codes, uint real,
                                                                 uint block, __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint n = (uint)get_local_id(0) %% 16u;
    uint at[32];
    for (uint m = 0u; m < 32u; ++m) at[m] = m < count ? (codes ? rows[2u * (first + m)] : first + m) * inner : 0u;
    float8 acc0 = (float8)(0.0f), acc1 = (float8)(0.0f), acc2 = (float8)(0.0f), acc3 = (float8)(0.0f);
    for (uint k0 = 0u; k0 < inner; k0 += 16u) {
        uint4 lo = (uint4)(0u), hi = (uint4)(0u);
        if (real && codes == 4u) {
            const uint2 c = vload2(0, (const __global uint*)(row + k0 / 2u));
            lo = (uint4)(KHRONOS_OPENCL1_BASE__FAST_WORD(c.s0 & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD((c.s0 >> 8) & 0xFFu),
                         KHRONOS_OPENCL1_BASE__FAST_WORD((c.s0 >> 16) & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD(c.s0 >> 24));
            hi = (uint4)(KHRONOS_OPENCL1_BASE__FAST_WORD(c.s1 & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD((c.s1 >> 8) & 0xFFu),
                         KHRONOS_OPENCL1_BASE__FAST_WORD((c.s1 >> 16) & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD(c.s1 >> 24));
        } else if (real && codes) {
            const uint4 c = vload4(0, (const __global uint*)(row + k0));
            lo = (uint4)(KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s0), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s0 >> 16),
                         KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s1), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s1 >> 16));
            hi = (uint4)(KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s2), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s2 >> 16),
                         KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s3), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s3 >> 16));
        } else if (real) {
            lo = vload4(0, (const __global uint*)(row + 2u * k0));
            hi = vload4(1, (const __global uint*)(row + 2u * k0));
        }
        const int8 w = (int8)((int)lo.s0, (int)lo.s1, (int)lo.s2, (int)lo.s3, (int)hi.s0, (int)hi.s1, (int)hi.s2, (int)hi.s3);
        KHRONOS_OPENCL1_BASE__FAST_TILE(0u, acc0)
        KHRONOS_OPENCL1_BASE__FAST_TILE(1u, acc1)
        KHRONOS_OPENCL1_BASE__FAST_TILE(2u, acc2)
        KHRONOS_OPENCL1_BASE__FAST_TILE(3u, acc3)
    }
    vstore8(acc0, 0, sums); vstore8(acc1, 1, sums); vstore8(acc2, 2, sums); vstore8(acc3, 3, sums);
#else
    for (uint k = 0u; k < 32u; ++k) sums[k] = 0.0f;
#endif
}

/* A lane's B fragment for a step of 16 columns from `row` (lane `n`'s weight row): the codes turned to halves through the held
 * table in registers, or the row's halves where `codes` is 0; zeros where `real` is 0. */
#define KHRONOS_OPENCL1_BASE__FAST_FRAGMENT(W, K0, CODES) { \
        uint4 lo = (uint4)(0u), hi = (uint4)(0u); \
        if (real && (CODES) == 4u) { \
            const uint2 c = vload2(0, (const __global uint*)(row + (K0) / 2u)); \
            lo = (uint4)(KHRONOS_OPENCL1_BASE__FAST_WORD(c.s0 & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD((c.s0 >> 8) & 0xFFu), \
                         KHRONOS_OPENCL1_BASE__FAST_WORD((c.s0 >> 16) & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD(c.s0 >> 24)); \
            hi = (uint4)(KHRONOS_OPENCL1_BASE__FAST_WORD(c.s1 & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD((c.s1 >> 8) & 0xFFu), \
                         KHRONOS_OPENCL1_BASE__FAST_WORD((c.s1 >> 16) & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD(c.s1 >> 24)); \
        } else if (real && (CODES)) { \
            const uint4 c = vload4(0, (const __global uint*)(row + (K0))); \
            lo = (uint4)(KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s0), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s0 >> 16), \
                         KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s1), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s1 >> 16)); \
            hi = (uint4)(KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s2), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s2 >> 16), \
                         KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s3), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s3 >> 16)); \
        } else if (real) { \
            lo = vload4(0, (const __global uint*)(row + 2u * (K0))); \
            hi = vload4(1, (const __global uint*)(row + 2u * (K0))); \
        } \
        W = (int8)((int)lo.s0, (int)lo.s1, (int)lo.s2, (int)lo.s3, (int)hi.s0, (int)hi.s1, (int)hi.s2, (int)hi.s3); \
    }
/* One engine step onto `ACC`: the 8 rows of `x` (halves, as bf16 where `block & 2`) against the fragment `w`. */
#define KHRONOS_OPENCL1_BASE__FAST_STEP(X, ACC, BF) \
    if (BF) { \
        for (uint m = 0u; m < 8u; ++m) X[m] = (short)khronos_opencl1_base__zzpackage_brain((ushort)X[m]); \
        ACC = intel_sub_group_bf16_bf16_matrix_mad_k16((short8)(X[0], X[1], X[2], X[3], X[4], X[5], X[6], X[7]), w, ACC); \
    } else { \
        ACC = intel_sub_group_f16_f16_matrix_mad_k16((short8)(X[0], X[1], X[2], X[3], X[4], X[5], X[6], X[7]), w, ACC); \
    }

/* ⭐ THE FAST GEMM, A SUB-GROUP'S 16 B ROWS BY 64 A ROWS (NN-311's fast contract: within its bound, one call the same bits every
 * run, not the items' bits): lane `n` its weight row `row`'s codes turned to halves in registers (▶ `FAST_FRAGMENT`), the A
 * side 64 rows from `first` (`count` of them in all) of `a`, a CONTIGUOUS copy of the call's activations, `inner` halves a row —
 * by the 2D block reads of `cl_intel_subgroup_2d_block_io` where the build has them (`KHRONOS_OPENCL1_BASE__BLOCK2D`: 8 rows by
 * 16 halves a read, the rows past `count` zeros), else a block read a row. Each answer's sum the steps of 16 in the columns'
 * order on one accumulator. `sums[8t + m]`: B row `n`'s answer against A row `first + 8t + m`. `MEASURED` on the B70 as a
 * prototype (measurements/2026-12-20_fast_gemm_xmx_b70.md, `micro_fx.py`): 9216 x 2560 x 163 at 8 bits 150 – 250 us,
 * where the work-group's tile took 637. */
static inline void khronos_opencl1_base__zzpackage_xmx_fast_wide(float* sums, const __global uchar* row, const __global ushort* a,
                                                                 const __global ushort* levels, uint first, uint count, uint inner, uint codes,
                                                                 uint real, uint block, __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint n = (uint)get_local_id(0) %% 16u;
    float8 acc[8];
    for (uint t = 0u; t < 8u; ++t) acc[t] = (float8)(0.0f);
#ifdef KHRONOS_OPENCL1_BASE__BLOCK2D
#define KHRONOS_OPENCL1_BASE__WIDE_X(X, T) { \
        ushort r8[8]; \
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)a, (int)(2u * inner), (int)count, (int)(2u * inner), \
                                                  (int2)((int)k0, (int)(first + 8u * (T))), r8); \
        for (uint m = 0u; m < 8u; ++m) X[m] = (short)r8[m]; \
    }
#else
#define KHRONOS_OPENCL1_BASE__WIDE_X(X, T) \
        for (uint m = 0u; m < 8u; ++m) \
            X[m] = first + 8u * (T) + m < count ? (short)intel_sub_group_block_read_us(a + (ulong)(first + 8u * (T) + m) * inner + k0) : (short)0;
#endif
    /* one loop a mode — the codes' width and the engine's operand type constants in each, so nothing is decided in the loop; all
     * eight tiles every step, the rows past `count` read as zeros */
#define KHRONOS_OPENCL1_BASE__WIDE_LOOP(CODES, BF) \
    for (uint k0 = 0u; k0 < inner; k0 += 16u) { \
        int8 w; \
        KHRONOS_OPENCL1_BASE__FAST_FRAGMENT(w, k0, CODES) \
        for (uint t = 0u; t < 8u; ++t) { \
            short x[8]; \
            KHRONOS_OPENCL1_BASE__WIDE_X(x, t) \
            KHRONOS_OPENCL1_BASE__FAST_STEP(x, acc[t], BF) \
        } \
    }
    if (block & 2u) {
        if (codes == 4u) { KHRONOS_OPENCL1_BASE__WIDE_LOOP(4u, 1) } else if (codes) { KHRONOS_OPENCL1_BASE__WIDE_LOOP(8u, 1) } else { KHRONOS_OPENCL1_BASE__WIDE_LOOP(0u, 1) }
    } else {
        if (codes == 4u) { KHRONOS_OPENCL1_BASE__WIDE_LOOP(4u, 0) } else if (codes) { KHRONOS_OPENCL1_BASE__WIDE_LOOP(8u, 0) } else { KHRONOS_OPENCL1_BASE__WIDE_LOOP(0u, 0) }
    }
#undef KHRONOS_OPENCL1_BASE__WIDE_LOOP
#undef KHRONOS_OPENCL1_BASE__WIDE_X
    for (uint t = 0u; t < 8u; ++t) vstore8(acc[t], t, sums);
#else
    for (uint k = 0u; k < 64u; ++k) sums[k] = 0.0f;
#endif
}

/* ⭐ …AND A FEW A ROWS, THE COLUMNS SPLIT OVER THE BLOCK (NN-311's fast contract): the block's 16 sub-groups one tile of 16 B
 * rows (lane `n` row `row`) by `8 · mt` A rows (`mt` 1, 2 or 4) from `first`, sub-group `s` the columns' `s`-th sixteenth (whole
 * 16s), the A rows read through `rows` (a pair's x row its `rows[2i]`; `first + i` where `codes` is 0) by a block read a row
 * (`block & 1`, `a` on sixteen bytes), else a lane's own load.
 * The sixteen parts meet in the block's shared memory (`TILE` past the folds' scratch) and are added in the sub-groups' order
 * by sub-group 0 — a fixed order, so one call the same bits every run; `sums[8t + m]` then sub-group 0's (B row `n`, A row
 * `first + 8t + m`). Every lane of the block reaches the barrier. */
static inline void khronos_opencl1_base__zzpackage_xmx_fast_split(float* sums, const __global uchar* row, const __global ushort* a,
                                                                  const __global uint* rows, const __global ushort* levels, uint first, uint count,
                                                                  uint inner, uint codes, uint real, uint block, uint mt, __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint lid = (uint)get_local_id(0), n = lid %% 16u, s = lid / 16u;
    __local float* part = zz_lanes + %(tile_at)du;
    uint at[32];
    for (uint m = 0u; m < 32u; ++m) at[m] = m < 8u * mt && first + m < count ? (codes ? rows[2u * (first + m)] : first + m) * inner : 0xFFFFFFFFu;
    float8 acc[4];
    for (uint t = 0u; t < 4u; ++t) acc[t] = (float8)(0.0f);
    const uint steps = inner / 16u, k_lo = 16u * ((steps * s) / 16u), k_hi = 16u * ((steps * (s + 1u)) / 16u);
    for (uint k0 = k_lo; k0 < k_hi; k0 += 16u) {
        int8 w;
        KHRONOS_OPENCL1_BASE__FAST_FRAGMENT(w, k0, codes)
        for (uint t = 0u; t < 4u; ++t) {
            if (t >= mt) break;
            short x[8];
            for (uint m = 0u; m < 8u; ++m)
                x[m] = at[8u * t + m] == 0xFFFFFFFFu ? (short)0
                     : (block & 1u) ? (short)intel_sub_group_block_read_us(a + at[8u * t + m] + k0) : (short)a[at[8u * t + m] + k0 + n];
            KHRONOS_OPENCL1_BASE__FAST_STEP(x, acc[t], block & 2u)
        }
    }
    for (uint t = 0u; t < 4u; ++t) {
        if (t >= mt) break;
        float v[8]; vstore8(acc[t], 0, v);
        for (uint m = 0u; m < 8u; ++m) part[((s * 4u + t) * 8u + m) * 16u + n] = v[m];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint t = 0u; t < 4u; ++t)
        for (uint m = 0u; m < 8u; ++m) {
            float sum = 0.0f;
            if (s == 0u && t < mt) {
                sum = part[(t * 8u + m) * 16u + n];
                for (uint q = 1u; q < 16u; ++q) sum += part[((q * 4u + t) * 8u + m) * 16u + n];
            }
            sums[8u * t + m] = sum;
        }
    barrier(CLK_LOCAL_MEM_FENCE);
#else
    for (uint k = 0u; k < 32u; ++k) sums[k] = 0.0f;
#endif
}
#undef KHRONOS_OPENCL1_BASE__FAST_FRAGMENT
#undef KHRONOS_OPENCL1_BASE__FAST_STEP

/* ⭐ THE FAST GEMM A WORK-GROUP'S TILE AT A TIME (NN-311's tiling): the block's 16 sub-groups one tile of `32 · 16 / sp` B rows
 * (weight rows, from `r0`) by `32 · sp` A rows (from `first`, `count` of them real), `sp` 2 or 4. A step of 64 columns at a
 * time the block stages its B rows' codes turned to halves (the levels held, ▶ `pairs_stage`, `words_stage`; a row of halves
 * where `codes` is 0) and its A rows' halves in the block's shared memory (`TILE` past the folds' scratch), every lane a
 * share, then each sub-group runs its 32 B rows by 32 A rows from there — two steps of 16 columns, 2 x 4 of
 * `intel_sub_group_f16_f16_matrix_mad_k16` a step, the A side's rows by the sub-group's block reads of the shared memory.
 * Each answer's sum is the steps of 16 in the columns' order onto one accumulator from the same halves as
 * `xmx_fast_rows`'s, so the same bits as it; a code is turned into its level once a block, where `xmx_fast_rows` turned it once
 * an item of 8 – 32 A rows. `sums[(8 · nt + 2 · ... )]`: `sums[(4 · nt + mt) · 8 + m]` the answer of B row `r0 + 32 · (s mod
 * (16 / sp)) + 16 · nt + n` and A row `first + 32 · (s / (16 / sp)) + 8 · mt + m`, sub-group `s` and its lane `n`. */
static inline void khronos_opencl1_base__zzpackage_xmx_tiled(float* sums, const __global uchar* b, uint row_bytes, uint b_rows, uint r0,
                                                             const __global ushort* a, const __global uint* rows, uint first, uint count, uint inner,
                                                             uint codes, uint sp, const __global ushort* levels, __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint lid = (uint)get_local_id(0), n = lid %% 16u, s = lid / 16u, sr = 16u / sp, RW = 32u * sr, PW = 32u * sp;
    const uint srow = s %% sr, spos = s / sr;
    __local ushort* bs = (__local ushort*)(zz_lanes + %(tile_at)du);
    __local ushort* as = bs + RW * 64u;
    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
    for (uint k0 = 0u; k0 < inner; k0 += 64u) {
        for (uint e = lid; e < 4u * RW; e += 256u) {
            const uint r = e / 4u, h = e %% 4u, g = r0 + r;
            uint8 v = (uint8)(0u);
            if (g < b_rows) {
                const __global uchar* row = b + (ulong)g * row_bytes;
                if (codes == 8u) {
                    const uint4 c = vload4(0, (const __global uint*)(row + k0 + 16u * h));
                    v = (uint8)(KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s0), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s0 >> 16),
                                KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s1), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s1 >> 16),
                                KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s2), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s2 >> 16),
                                KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s3), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s3 >> 16));
                } else if (codes == 4u) {
                    const uint2 c = vload2(0, (const __global uint*)(row + (k0 + 16u * h) / 2u));
                    v = (uint8)(KHRONOS_OPENCL1_BASE__FAST_WORD(c.s0 & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD((c.s0 >> 8) & 0xFFu),
                                KHRONOS_OPENCL1_BASE__FAST_WORD((c.s0 >> 16) & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD(c.s0 >> 24),
                                KHRONOS_OPENCL1_BASE__FAST_WORD(c.s1 & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD((c.s1 >> 8) & 0xFFu),
                                KHRONOS_OPENCL1_BASE__FAST_WORD((c.s1 >> 16) & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD(c.s1 >> 24));
                } else {
                    v = vload8(0, (const __global uint*)(row + 2u * (k0 + 16u * h)));
                }
            }
            /* the B plane `h`: 16 rows a group, a row's 8 words its column — `block_read8` hands lane `n` row `n`'s 8 words */
            __local uint* bp = (__local uint*)bs + h * (RW * 8u) + (r / 16u) * 128u + (r %% 16u);
            bp[0] = v.s0; bp[16] = v.s1; bp[32] = v.s2; bp[48] = v.s3; bp[64] = v.s4; bp[80] = v.s5; bp[96] = v.s6; bp[112] = v.s7;
        }
        for (uint e = lid; e < 4u * PW; e += 256u) {
            const uint p = e / 4u, h = e %% 4u;
            ushort16 v = (ushort16)(0);
            if (p < count) {
                const uint ar = codes ? rows[2u * (first + p)] : first + p;
                v = vload16(0, a + (ulong)ar * inner + k0 + 16u * h);
            }
            /* the A plane `h`: a row's 16 halves after the last's — `block_read_us8` hands lane `n` eight rows' element `n` */
            vstore16(v, 0, as + h * (PW * 16u) + 16u * p);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint h = 0u; h < 4u; ++h) {
            const __local uint* bp = (const __local uint*)bs + h * (RW * 8u) + (2u * srow) * 128u;
            const int8 b0 = as_int8(intel_sub_group_block_read8(bp));
            const int8 b1 = as_int8(intel_sub_group_block_read8(bp + 128u));
            const __local ushort* ap = as + h * (PW * 16u) + 16u * (32u * spos);
            const short8 a0 = as_short8(intel_sub_group_block_read_us8(ap));
            const short8 a1 = as_short8(intel_sub_group_block_read_us8(ap + 128u));
            const short8 a2 = as_short8(intel_sub_group_block_read_us8(ap + 256u));
            const short8 a3 = as_short8(intel_sub_group_block_read_us8(ap + 384u));
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00); c01 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c01);
            c02 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b0, c02); c03 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b0, c03);
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c10); c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
            c12 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b1, c12); c13 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b1, c13);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    vstore8(c00, 0, sums); vstore8(c01, 1, sums); vstore8(c02, 2, sums); vstore8(c03, 3, sums);
    vstore8(c10, 4, sums); vstore8(c11, 5, sums); vstore8(c12, 6, sums); vstore8(c13, 7, sums);
#else
    for (uint k = 0u; k < 64u; ++k) sums[k] = 0.0f;
#endif
}
/* ⭐ THE FAST GEMM A WORK-GROUP'S TILE, THE A SIDE BY 2D BLOCK READS (the six products' float path, NN-311): the block's 16
 * sub-groups one tile of 64 B rows (from `r0`) by 256 A rows (from `first`, `count` of them real) — sub-group `s` the B rows
 * `r0 + 32 · (s mod 2)` and the A rows `first + 32 · (s / 2)`, 2 x 4 of `intel_sub_group_f16_f16_matrix_mad_k16` a step of 16.
 * A step of 32 columns at a time the block turns its B rows' codes into halves once, in shared memory as the DPAS's B wants
 * them (▶ `xmx_tiled`'s planes), every lane a share; each sub-group reads its A rows from `a` — `rows_all` contiguous rows of
 * `inner` halves on 64 bytes (the door's copy) — by Intel's 2D block reads. The sums the
 * steps of 16 in the columns' order onto one accumulator: one order a call. `sums` laid as `xmx_tiled`'s with `sp` 8. */
static inline void khronos_opencl1_base__zzpackage_xmx_wg(float* sums, const __global uchar* b, uint row_bytes, uint b_rows, uint r0,
                                                          const __global ushort* a, uint first, uint count, uint rows_all, uint inner, uint codes,
                                                          const __global ushort* levels, __local float* zz_lanes) {
#ifdef KHRONOS_OPENCL1_BASE__XMX
    const uint lid = (uint)get_local_id(0), s = lid / 16u, srow = s %% 2u, spos = s / 2u;
    __local uint* tile = (__local uint*)(zz_lanes + %(tile_at)du);     /* two planes of 1,024 words, a step's in turn */
    const int p0 = (int)(first + 32u * spos);
    const bool live = 32u * spos < count;
    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
    for (uint k0 = 0u, buf = 0u; k0 < inner; k0 += 32u, buf ^= 1u) {
        __local uint* bs = tile + 1024u * buf;
        if (lid < 128u) {                                     /* 64 rows x 2 halves of the step: a row's 16 codes a lane */
            const uint r = lid / 2u, h = lid %% 2u, g = r0 + r;
            uint8 v = (uint8)(0u);
            if (g < b_rows) {
                const __global uchar* row = b + (ulong)g * row_bytes;
                if (codes == 8u) {
                    const uint4 c = vload4(0, (const __global uint*)(row + k0 + 16u * h));
                    v = (uint8)(KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s0), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s0 >> 16),
                                KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s1), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s1 >> 16),
                                KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s2), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s2 >> 16),
                                KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s3), KHRONOS_OPENCL1_BASE__FAST_PAIR(c.s3 >> 16));
                } else if (codes == 4u) {
                    const uint2 c = vload2(0, (const __global uint*)(row + (k0 + 16u * h) / 2u));
                    v = (uint8)(KHRONOS_OPENCL1_BASE__FAST_WORD(c.s0 & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD((c.s0 >> 8) & 0xFFu),
                                KHRONOS_OPENCL1_BASE__FAST_WORD((c.s0 >> 16) & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD(c.s0 >> 24),
                                KHRONOS_OPENCL1_BASE__FAST_WORD(c.s1 & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD((c.s1 >> 8) & 0xFFu),
                                KHRONOS_OPENCL1_BASE__FAST_WORD((c.s1 >> 16) & 0xFFu), KHRONOS_OPENCL1_BASE__FAST_WORD(c.s1 >> 24));
                } else {
                    v = vload8(0, (const __global uint*)(row + 2u * (k0 + 16u * h)));
                }
            }
            /* row block r/16, half h: dword i of lane r%%16 at ((r/16) * 2 + h) * 128 + 16 i + r%%16 */
            __local uint* bp = bs + ((r / 16u) * 2u + h) * 128u + (r %% 16u);
            bp[0] = v.s0; bp[16] = v.s1; bp[32] = v.s2; bp[48] = v.s3; bp[64] = v.s4; bp[80] = v.s5; bp[96] = v.s6; bp[112] = v.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (live) {
            /* no prefetch of the next step's A rows: without it the tile runs 1.04 – 1.16x faster on every shape measured (`MEASURED` on
             * the B70, micro_fd3.py warmed half a second a variant, both orders: measurements/2026-12-21_six_float_xmx_b70.md) */
            for (uint h = 0u; h < 2u; ++h) {
                short8 av[4];
                for (int t = 0; t < 4; ++t) {
                    ushort x[8];
                    intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)a, (int)(2u * inner), (int)rows_all, (int)(2u * inner), (int2)((int)(k0 + 16u * h), p0 + 8 * t), x);
                    av[t] = as_short8((ushort8)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]));
                }
                const int8 b0 = as_int8(intel_sub_group_block_read8(bs + ((2u * srow) * 2u + h) * 128u));
                const int8 b1 = as_int8(intel_sub_group_block_read8(bs + ((2u * srow + 1u) * 2u + h) * 128u));
                c00 = intel_sub_group_f16_f16_matrix_mad_k16(av[0], b0, c00); c01 = intel_sub_group_f16_f16_matrix_mad_k16(av[1], b0, c01);
                c02 = intel_sub_group_f16_f16_matrix_mad_k16(av[2], b0, c02); c03 = intel_sub_group_f16_f16_matrix_mad_k16(av[3], b0, c03);
                c10 = intel_sub_group_f16_f16_matrix_mad_k16(av[0], b1, c10); c11 = intel_sub_group_f16_f16_matrix_mad_k16(av[1], b1, c11);
                c12 = intel_sub_group_f16_f16_matrix_mad_k16(av[2], b1, c12); c13 = intel_sub_group_f16_f16_matrix_mad_k16(av[3], b1, c13);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);                             /* the planes free before the block's next tile turns its first step */
    vstore8(c00, 0, sums); vstore8(c01, 1, sums); vstore8(c02, 2, sums); vstore8(c03, 3, sums);
    vstore8(c10, 4, sums); vstore8(c11, 5, sums); vstore8(c12, 6, sums); vstore8(c13, 7, sums);
#else
    for (uint k = 0u; k < 64u; ++k) sums[k] = 0.0f;
#endif
}
#undef KHRONOS_OPENCL1_BASE__FAST_TILE
#undef KHRONOS_OPENCL1_BASE__FAST_PAIR
#undef KHRONOS_OPENCL1_BASE__FAST_LEVEL
#undef KHRONOS_OPENCL1_BASE__FAST_WORD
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


def int8_shape():
    """fastGEMMint8's sub-group tile (`overrides/int8_shape.cuh`'s `INT8_MT` and `INT8_NT`), which the tile's helper is written for."""
    text = open(os.path.join(os.path.dirname(OVERRIDES), 'int8_shape.cuh'), encoding='utf-8').read()
    return {'mt': int(re.search(r'#define %s__INT8_MT (\d+)u' % FAMILY.upper(), text).group(1)),
            'nt': int(re.search(r'#define %s__INT8_NT (\d+)u' % FAMILY.upper(), text).group(1)),
            'sgm': int(re.search(r'#define %s__INT8_SGM (\d+)u' % FAMILY.upper(), text).group(1)),
            'sgn': int(re.search(r'#define %s__INT8_SGN (\d+)u' % FAMILY.upper(), text).group(1)), 'levels': LEVELS, 'tile_at': 8 * LANES_MAX}


def scratch_plus_rows():
    """The family's kernels whose scratch holds 2,912 floats more (`overrides/kernels.cuh`'s `SCRATCH_PLUS_ROWS`), by kernel."""
    text = open(OVERRIDES, encoding='utf-8').read()
    at = text.find('#define %s__SCRATCH_PLUS_ROWS(X)' % FAMILY.upper())
    return set() if at < 0 else {b + '__kernel' for b in re.findall(r'X\((\w+)\)', text[at:].split('\n\n', 1)[0])}


def tile_scratch_rows():
    """The family's kernels whose scratch holds the fast GEMM's tile (`overrides/kernels.cuh`'s `TILE_SCRATCH_ROWS`), by kernel."""
    text = open(OVERRIDES, encoding='utf-8').read()
    at = text.find('#define %s__TILE_SCRATCH_ROWS(X)' % FAMILY.upper())
    return set() if at < 0 else {b + '__kernel' for b in re.findall(r'X\((\w+)\)', text[at:].split('\n\n', 1)[0])}


def large_register_rows():
    """The family's kernels built a second time with the large register file (`overrides/kernels.cuh`'s `LARGE_REGISTER_ROWS`), by kernel."""
    text = open(OVERRIDES, encoding='utf-8').read()
    at = text.find('#define %s__LARGE_REGISTER_ROWS(X)' % FAMILY.upper())
    return [] if at < 0 else [b + '__kernel' for b in re.findall(r'X\((\w+)\)', text[at:].split('\n\n', 1)[0])]


def i8_tile_scratch_rows():
    """The family's kernels whose scratch holds fastGEMMint8's 4-bit planes (`overrides/kernels.cuh`'s `I8_TILE_SCRATCH_ROWS`), by kernel."""
    text = open(OVERRIDES, encoding='utf-8').read()
    at = text.find('#define %s__I8_TILE_SCRATCH_ROWS(X)' % FAMILY.upper())
    return set() if at < 0 else {b + '__kernel' for b in re.findall(r'X\((\w+)\)', text[at:].split('\n\n', 1)[0])}


def i8_tile_floats():
    """fastGEMMint8's two 4-bit planes, in floats: two of the work-group's weight rows by eight words (▶ `xmx_i8_regs4`)."""
    shape = int8_shape()
    return 2 * 16 * shape['nt'] * shape['sgn'] * 8


def xmx_rows():
    """The family's kernels that run as sub-groups of 16 on a card built with the matrix engines (`overrides/kernels.cuh`'s
    `XMX_ROWS`), by kernel."""
    text = open(OVERRIDES, encoding='utf-8').read()
    at = text.find('#define %s__XMX_ROWS(X)' % FAMILY.upper())
    return set() if at < 0 else {b + '__kernel' for b in re.findall(r'X\((\w+)\)', text[at:].split('\n\n', 1)[0])}


def a_tile_scratch_rows():
    """The family's kernels whose scratch holds A's tile (`overrides/kernels.cuh`'s `A_TILE_SCRATCH_ROWS`), by kernel."""
    text = open(OVERRIDES, encoding='utf-8').read()
    at = text.find('#define %s__A_TILE_SCRATCH_ROWS(X)' % FAMILY.upper())
    return set() if at < 0 else {b + '__kernel' for b in re.findall(r'X\((\w+)\)', text[at:].split('\n\n', 1)[0])}


def wg_scratch_rows():
    """The family's kernels whose scratch holds the six products' tile (`overrides/kernels.cuh`'s `WG_SCRATCH_ROWS`), by kernel."""
    text = open(OVERRIDES, encoding='utf-8').read()
    at = text.find('#define %s__WG_SCRATCH_ROWS(X)' % FAMILY.upper())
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


def write(prog, roots, ext_skip, raw_typedefs, definitions, sub_group_16=frozenset(), plus=frozenset(), xmx=frozenset(), tiled=frozenset(),
          a_tiled=frozenset(), i8_tiled=frozenset(), wg=frozenset()):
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
                        out.append(INLINE_DEFINITION + definitions + AT_DEFINITION + RO_AT_DEFINITION + LEVELS_DEFINITION + SUB_GROUPS_DEFINITION
                                   + DOT4_DEFINITION + XMX_DEFINITION % {'levels': LEVELS, 'tile_at': 8 * LANES_MAX} + I8_DEFINITION % int8_shape())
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
                                  '  __local float zz_scratch[%s];\n  __local float* zz_lanes = zz_scratch + %s;\n' % (
                                      SCRATCH + (' + 2912' if n in plus else '')
                                      + (' + %d' % (7 * LANES_MAX + (TILE_FLOATS if n in tiled else A_TILE_FLOATS if n in a_tiled
                                                                     else i8_tile_floats() if n in i8_tiled else WG_FLOATS if n in wg else 0))
                                         if n in xmx else ''), FOLD_AT)
                                  if n in prog.needs_lanes else ''),
                              text, count=1, flags=re.S)
            if n in sub_group_16:
                # ⭐ A KERNEL WHOSE RUNS ARE SUB-GROUPS: 16 lanes on a card built with Intel's sub-groups (▶ `run16_sum`)
                text = '#ifdef %s\n__attribute__((intel_reqd_sub_group_size(16)))\n#endif\n' % SUB_GROUPS + text
            elif n in xmx:
                # ⭐ A SUB-GROUP'S KERNEL, its lanes 16 on a card built with the matrix engines' extension (▶ XMX_DEFINITION)
                text = '#ifdef %s\n__attribute__((intel_reqd_sub_group_size(16)))\n#endif\n' % XMX + text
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
    xmx_roots = xmx_rows()
    if xmx_roots - set(roots):
        sys.exit('⛔ XMX_ROWS names a kernel the program does not have: %s' % ', '.join(sorted(xmx_roots - set(roots))))
    if xmx_roots & sg_roots:
        sys.exit('⛔ a kernel in both SUB_GROUP_16_ROWS and XMX_ROWS: %s' % ', '.join(sorted(xmx_roots & sg_roots)))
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
    text = two.long_literals(write(prog, set(roots), skip, raw, definitions, sg_roots, scratch_plus_rows(), xmx_roots, tile_scratch_rows(),
                                   a_tile_scratch_rows(), i8_tile_scratch_rows(), wg_scratch_rows()))   # ▶ the 2.0 generator's LONG_LONG
    if os.path.exists(two.CLANG):
        cl = os.path.join(tmp, 'k.cl'); open(cl, 'w').write(text)
        for macro in ([], ['-D' + READ_ONLY]):   # the program both ways a card builds it
            c = subprocess.run([two.CLANG, '-x', 'cl', '-cl-std=CL1.2', '-target', 'amdgcn-amd-amdhsa', '-mcpu=gfx906',
                                '-fsyntax-only', '-w'] + macro + [cl], capture_output=True, text=True)
            if c.returncode != 0:
                sys.exit('⛔ the kernels are not valid OpenCL C 1.2%s:\n' % (' with ' + macro[0] if macro else '') + c.stderr[:3000])
    lit = ''.join('    "%s\\n"\n' % l.replace('\\', '\\\\').replace('"', '\\"') for l in text.split('\n'))
    large = large_register_rows()
    if set(large) - set(roots):
        sys.exit('⛔ LARGE_REGISTER_ROWS names a kernel the program does not have: %s' % ', '.join(sorted(set(large) - set(roots))))
    with open(sys.argv[1], 'w') as f:
        f.write('/* GENERATED by scripts/opencl1_kernel_source.py — do not edit, and do not check in. */\n'
                'extern "C" const char %s__kernel_source[];\n'
                'extern "C" const char %s__kernel_source[] =\n%s;\n'
                '/* how many kernels it holds: the family sizes its table of made kernels from this */\n'
                'extern "C" const unsigned %s__kernel_count;\n'
                'extern "C" const unsigned %s__kernel_count = %du;\n'
                '/* the kernels built a second time with the large register file, a null at the end */\n'
                'extern "C" const char* const %s__large_register_kernels[];\n'
                'extern "C" const char* const %s__large_register_kernels[] = { %s0 };\n'
                % (FAMILY, FAMILY, lit, FAMILY, FAMILY, len(roots), FAMILY, FAMILY, ''.join('"%s", ' % k for k in large)))
    print('✅ %d kernels from %s and %d of the family\'s own, %d functions in reach, %d lines of OpenCL C 1.2; %d into an arena, %d through the folds, '
          '%d kernels and %d functions through the read-only arenas%s' % (
              len(roots) - len(own), ', '.join(with_doors), len(own), len(prog.reached), text.count('\n'), len(prog.needs_arena), len(prog.needs_lanes),
              len(prog.needs_ro & ro_roots), len(prog.needs_ro - ro_roots), ', checked for gfx906 both ways' if os.path.exists(two.CLANG) else ''))
    if os.environ.get('OPENCL1_PROGRAM'):
        open(os.environ['OPENCL1_PROGRAM'], 'w').write(text)


if __name__ == '__main__':
    main()
