#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_KERNELS_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_KERNELS_CUH
/* ══ WHAT THE OVERRIDES SHARE — amd_rocm_base ══════════════════════════════════════════════════════════════════════
 * What more than one file beside this is written with: the wave's constants, the 4-bit levels as `v_perm_b32` finds
 * them, two half pairs' dot, the blocks the card holds at once, the half an output holds, the value of the lane
 * `m` away, a half read by the scalar unit and the sum of 128 squares in the fold's order — as nn's bodies share theirs
 * in `nn/gpu/kernels/kernels.cuh`. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>

#define AMD_ROCM_BASE__ZZPRIVATE_WAVE      64u
#define AMD_ROCM_BASE__ZZPRIVATE_ROWS      4u        /* rows a block, one a wave */
#define AMD_ROCM_BASE__ZZPRIVATE_BOUNDS    __launch_bounds__(256)

/* ⭐ THE MATRIX CORES OF THE CARD A PASS COMPILES FOR — the MI cards' MFMA (gfx908 on) and the Radeons' WMMA (RDNA4:
 *   gfx1200, gfx1201, in the wave64 this family is built in), one 16 × 16 × 16 product of halves summed in floats: a lane
 *   holds four halves of A's row `l % 16`, four of B's column `l % 16` at the same columns `4 (l / 16) ..`, and four of D's
 *   rows `4 (l / 16) ..` at column `l % 16` — AMD's layout for MFMA's 16 × 16 × 16 (▶ expert.cuh's tile); `MEASURED` on
 *   the MI355X (gfx950, 2026-12-02): every window case and tile within the bench's bound of nn's host body. WMMA on gfx12
 *   in wave64 takes A and B so too, and gives D's rows by `matrix_rows` below (its middle two blocks swapped). 0 where the
 *   card has none (the MI50, and every other target): the kernels keep their `dot2`. */
#if defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
#define AMD_ROCM_BASE__ZZPACKAGE_MATRIX 1
#elif defined(__gfx1200__) || defined(__gfx1201__)
#define AMD_ROCM_BASE__ZZPACKAGE_MATRIX 2
#else
#define AMD_ROCM_BASE__ZZPACKAGE_MATRIX 0
#endif
#if AMD_ROCM_BASE__ZZPACKAGE_MATRIX
typedef _Float16 amd_rocm_base__matrix_half4 __attribute__((ext_vector_type(4)));
typedef float amd_rocm_base__matrix_float4 __attribute__((ext_vector_type(4)));
static __device__ inline amd_rocm_base__matrix_float4 amd_rocm_base__zzpackage_matrix(amd_rocm_base__matrix_half4 first, amd_rocm_base__matrix_half4 second,
                                                                                       amd_rocm_base__matrix_float4 c) {
#if AMD_ROCM_BASE__ZZPACKAGE_MATRIX == 1
    return __builtin_amdgcn_mfma_f32_16x16x16f16(first, second, c, 0, 0, 0);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w64_gfx12(first, second, c);
#endif
}
/* ⭐ THE RESULT'S ROWS A LANE HOLDS — its four floats are rows `4 · matrix_rows(l / 16) ..` at column `l % 16`. A's and B's
 *   operands are the same on both instructions (A's row and B's column `l % 16`, a lane group and a register one k), but
 *   WMMA on gfx12 in wave64 swaps the result's middle two row blocks: lanes 16 – 31 hold rows 8 – 11 and lanes 32 – 47
 *   rows 4 – 7 (`MEASURED` the RX 9070 XT, gfx1201, ROCm 7.2.0, 2026-12-02: one-hot operands through the builtin, every lane
 *   and register's place; MFMA's are `l / 16` itself). */
static __device__ inline uint32_t amd_rocm_base__zzpackage_matrix_rows(uint32_t group) {
#if AMD_ROCM_BASE__ZZPACKAGE_MATRIX == 2
    return group == 1u ? 2u : group == 2u ? 1u : group;
#else
    return group;
#endif
}
/* Two staged words — four halves — as a matrix operand. */
static __device__ inline amd_rocm_base__matrix_half4 amd_rocm_base__zzpackage_matrix_halves(uint32_t lo, uint32_t hi) {
    return __builtin_bit_cast(amd_rocm_base__matrix_half4, make_uint2(lo, hi));
}
#endif

/* The levels of four codes — 16 bits of a row, low nibble first — packed as four int8. */
static __device__ inline uint32_t amd_rocm_base__zzpackage_levels4(const uint32_t* lev, uint32_t codes) {
    const uint32_t spread = (codes & 0xFu) | ((codes & 0xF0u) << 4) | ((codes & 0xF00u) << 8) | ((codes & 0xF000u) << 12);
    const uint32_t pick = spread & 0x07070707u, top = ((spread >> 3) & 0x01010101u) * 0xFFu;
    const uint32_t low = __builtin_amdgcn_perm(lev[1], lev[0], pick), high = __builtin_amdgcn_perm(lev[3], lev[2], pick);
    return (low & ~top) | (high & top);
}

/* Four int8 products summed onto `c`: `v_dot4_i32_i8`, which gfx906, gfx908, gfx90a, gfx942 and gfx950 have, or RDNA's
 *   `v_dot4_i32_iu8` with both operands signed (the Radeons `amd_rocm10` takes); any other target sums the four itself, to the
 *   same integer. `MEASURED` (hipcc 7.14, compile only, 2026-12-22): `__builtin_amdgcn_sdot4` builds for gfx90a, gfx942 and
 *   gfx950. */
static __device__ inline int32_t amd_rocm_base__zzpackage_dot4(uint32_t first, uint32_t second, int32_t c) {
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
    return __builtin_amdgcn_sdot4((int)first, (int)second, c, false);
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, (int)first, true, (int)second, c, false);
#else
    for (uint32_t i = 0u; i < 4u; ++i)
        c += (int32_t)(int8_t)(uint8_t)(first >> (8u * i)) * (int32_t)(int8_t)(uint8_t)(second >> (8u * i));
    return c;
#endif
}
/* nn's sixteen 4-bit int8 levels, four a register, as `levels4` reads them. */
static __device__ inline void amd_rocm_base__zzpackage_levels_int8(uint32_t* lev) {
    const int8_t* table = nn_base__turboquant__levels_int8(4u);
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w)
        lev[w] = (uint32_t)(uint8_t)table[4u * w] | ((uint32_t)(uint8_t)table[4u * w + 1u] << 8)
               | ((uint32_t)(uint8_t)table[4u * w + 2u] << 16) | ((uint32_t)(uint8_t)table[4u * w + 3u] << 24);
}
/* Row `r`'s scale, a half on two bytes, read from the card's memory as a global load (▶ turboquant.cuh's `global_byte`). */
static __device__ inline float amd_rocm_base__zzpackage_row_scale(const __attribute__((address_space(1))) uint8_t* luts, uint64_t r) {
    return nn__silicon__half_to_float((uint16_t)((uint32_t)luts[r * 2ull] | ((uint32_t)luts[r * 2ull + 1ull] << 8)));
}

/* The eight positive 4-bit levels' low and high bytes, as levels8 reads them. */
static __device__ inline void amd_rocm_base__zzpackage_tables(uint32_t* low, uint32_t* high) {
    const uint16_t* table = nn_base__turboquant__levels(4u) + 8u;
#pragma unroll
    for (uint32_t w = 0u; w < 2u; ++w) {
        low[w] = 0u; high[w] = 0u;
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            low[w]  |= ((uint32_t)table[4u * w + b] & 0xFFu) << (8u * b);
            high[w] |= ((uint32_t)table[4u * w + b] >> 8) << (8u * b);
        }
    }
}

static __device__ inline float amd_rocm_base__zzpackage_dot2(uint32_t first, uint32_t second, float c) {
    return nn__silicon__dot2(first, second, c);                         /* the family's — ▶ ../nn.cuh */
}

/* The device's compute units, kept per thread as `amd_rocm_base__zzpackage_resident`'s blocks are. */
static inline uint32_t amd_rocm_base__zzpackage_compute_units(void) {
    static thread_local int seen_device = -1;
    static thread_local uint32_t seen_units = 1u;
    int device = 0, units = 0;
    (void)hipGetDevice(&device);
    if (device != seen_device) {
        if (hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess || units < 1) units = 1;
        seen_device = device; seen_units = (uint32_t)units;
    }
    return seen_units;
}

/* Whether the bound card has the 32 × 32 matrix instructions the wide tiles are built for (gfx90a, gfx942, gfx950), asked once
 *   a device by its `gcnArchName`; and with it, whether its CU's shared memory is 64 KB or less (`small`, gfx90a and gfx942; 160
 *   KB on gfx950), where the tiles take their smaller shapes (▶ int8.cuh's `wide8_64`, expert.cuh's `tile_large`). */
static inline bool amd_rocm_base__zzpackage_matrix_card(bool* small) {
    static thread_local int seen_device = -1;
    static thread_local bool seen = false, seen_small = false;
    int device = 0;
    (void)hipGetDevice(&device);
    if (device != seen_device) {
        hipDeviceProp_t p;
        seen = hipGetDeviceProperties(&p, device) == hipSuccess
            && (strncmp(p.gcnArchName, "gfx90a", 6) == 0 || strncmp(p.gcnArchName, "gfx942", 6) == 0 || strncmp(p.gcnArchName, "gfx950", 6) == 0);
        seen_small = seen && p.maxSharedMemoryPerMultiProcessor <= 65536u;
        seen_device = device;
    }
    if (small) *small = seen_small;
    return seen;
}
/* ⭐ TWO WAVES A SIMD: a kernel's registers held to 256 a lane, for the tiles of which two blocks share a CU where its shared
 *   memory is 64 KB (▶ `matrix_card`). */
#define AMD_ROCM_BASE__ZZPACKAGE_TWO_WAVES __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2)))

/* ⭐ THE BLOCKS THE CARD HOLDS AT ONCE for `kernel` — its occupancy times the device's compute units. A row kernel
 *   loads its lanes' `x` once a wave before its first row, so a grid larger than the card holds pays that load again
 *   for every wave that follows, for a row or two each. `MEASURED` (test/src_gemv_27b_bench.cpp, MI50): the 27B's
 *   out-projection 153 us at 960 blocks, 72 us at 120. Kept per thread: two TP ranks are two threads, each on its
 *   own device. */
static inline uint32_t amd_rocm_base__zzpackage_resident(const void* kernel, uint32_t threads, size_t room) {
    struct seen { const void* kernel; int device; size_t room; uint32_t blocks; };
    static thread_local seen memo[32];
    static thread_local uint32_t used = 0u;
    int device = 0;
    (void)hipGetDevice(&device);
    for (uint32_t i = 0u; i < used; ++i)
        if (memo[i].kernel == kernel && memo[i].device == device && memo[i].room == room) return memo[i].blocks;
    int per = 0, units = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, kernel, (int)threads, room) != hipSuccess || per < 1) per = 1;
    if (hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess || units < 1) units = 1;
    const uint32_t blocks = (uint32_t)per * (uint32_t)units;
    if (used < 32u) memo[used++] = seen{kernel, device, room, blocks};
    return blocks;
}

/* ⭐ WHICH OF A TILE'S TWO SHAPES TAKES `tiles` TILES — `halved`, its slice half the columns, of which the card holds twice the
 *   blocks at once, or `whole`: the halved one wherever its rounds are as full as the whole one's or fuller. A round is the blocks
 *   the card holds at once, and the last round's empty places are lost; with no more tiles than CUs, the whole one, as a CU's second
 *   block would have no tile. `MEASURED` the MI300X (304 CUs, the GEMM timer's int8 and fast float doors,
 *   measurements/2026-12-23_cdna_tiles_mi300x.md): the halved one 1.07 – 1.28 times as fast at 320, 1,024 and 1,152 tiles (608
 *   and 304 places, the rounds as full), 3 – 4 % slower at 640 (608 places: two rounds, the second 32 tiles). */
static inline bool amd_rocm_base__zzpackage_rounds_halved(uint64_t tiles, const void* halved, const void* whole) {
    if (tiles <= (uint64_t)amd_rocm_base__zzpackage_compute_units()) return false;
    const uint64_t h = amd_rocm_base__zzpackage_resident(halved, 256u, 0), w = amd_rocm_base__zzpackage_resident(whole, 256u, 0);
    return h * ((tiles + h - 1u) / h) <= w * ((tiles + w - 1u) / w);
}

/* ⭐ A KERNEL WRITTEN FOR ONE ROW, OVER `rows` ROWS IN ONE LAUNCH — the grid's second dimension a row: row `r`'s blocks see
 *   `blockIdx.y` r, and the first dimension as `nn__silicon__block` and `nn__silicon__blocks` (▶ ../nn.cuh), so each row's
 *   blocks do what the one-row launch's `blocks` do, the same work to the same lanes. A launch refused is said and
 *   remembered as `nn__silicon__launch`'s is. */
static inline void amd_rocm_base__zzpackage_launch_rows(const void* kernel, const char* name, uint32_t blocks, uint32_t rows,
                                                        uint32_t threads, void** args) {
    if (blocks == 0u || rows == 0u) return;
    const hipError_t e = hipLaunchKernel(kernel, dim3(blocks, rows), dim3(threads), args, 0, 0);
    amd_rocm_base__zzpackage_queued = 1u;   /* the calling verb returns before the card has run it (▶ sys.cuh) */
    if (e != hipSuccess) {
        fprintf(stderr, AMD_ROCM_BASE__NAME ": %s did not launch (%u by %u blocks of %u): %s\n", name, blocks, rows, threads, hipGetErrorString(e));
        amd_rocm_base__zzpackage_launch_refused();
    }
}

/* ⭐ A FLOAT AS THE HALF AN OUTPUT HOLDS — nn's `zzabi_to_half`, the same bits and the same fault word, without its
 *   branches where the answer is a normal half. nn's conversion takes a case a branch, and on gfx906 it is most of a
 *   rotation's instructions (`MEASURED`, the ISA: 8 conversions a lane, ~150 lines each, against 48 shuffles). A float
 *   from 2^-14 up to 65520 is a normal half, rounded to nearest even at the 13th bit of its mantissa — nine integer
 *   instructions and a branch (the ISA); anything else, and so every subnormal, zero, infinity, NaN and overflow, is nn's own conversion.
 *   ⛔ NOT `v_cvt_f16_f32`, though it rounds the same way: the compiler folds the multiply before a conversion into
 *   `v_fma_mixlo_f16`, one rounding where nn's has two, and `MEASURED` 1 to 13 halves in 10^4-10^5 came out a last bit
 *   apart. Integers on the float's bits cannot be folded. `MEASURED` on gfx906 over all 2^32 floats: 0 halves and 0
 *   fault words differ from nn's, 503,308,288 inputs taking this path (the same sweep with its answer's low bit flipped
 *   finds all 503,308,288, so it can see a difference). */
static __device__ inline uint16_t amd_rocm_base__zzpackage_to_half(float f, unsigned int* overflowed) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f), a = u & 0x7FFFFFFFu;
    if (a - 0x38800000u < 0x477FF000u - 0x38800000u)    /* 2^-14 <= |f| < 65520 */
        return (uint16_t)(((u >> 16) & 0x8000u) | (((a + 0x0FFFu + ((a >> 13) & 1u)) >> 13) - (112u << 10)));
    return nn_base__half__from_float(f, overflowed);
}

/* ⭐ THE VALUE OF THE LANE `m` AWAY — `lane ^ m` — for `m` a power of two under 64, known when the caller is unrolled. A
 *   shuffle through `ds_bpermute` waits on the LDS crossbar, and a butterfly waits on it every stage; inside a row of 16
 *   lanes the move is a DPP modifier on a VALU instruction instead: 1 and 2 a quad's permutation, 4 a half-row's mirror then
 *   a quad's reversal, 8 a row's rotation by 8. Across rows, 16 is `ds_swizzle` (no address to compute) and 32 the
 *   shuffle. Only data moves, so a sum taken through it is the same bits as through `__shfl_xor`. */
static __device__ inline float amd_rocm_base__zzpackage_xor(float vector, uint32_t m) {
    const int b = __builtin_bit_cast(int, vector);
    int r;
    if (m == 1u)       r = __builtin_amdgcn_mov_dpp(b, 0xB1, 0xF, 0xF, false);        /* quad_perm [1,0,3,2] */
    else if (m == 2u)  r = __builtin_amdgcn_mov_dpp(b, 0x4E, 0xF, 0xF, false);        /* quad_perm [2,3,0,1] */
    else if (m == 4u)  r = __builtin_amdgcn_mov_dpp(__builtin_amdgcn_mov_dpp(b, 0x141, 0xF, 0xF, false), 0x1B, 0xF, 0xF, false);
    else if (m == 8u)  r = __builtin_amdgcn_mov_dpp(b, 0x128, 0xF, 0xF, false);       /* row_ror:8 */
    else if (m == 16u) r = __builtin_amdgcn_ds_swizzle(b, 0x401F);                    /* xor 16 inside 32 lanes */
    else               return AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR(vector, (int)m);
    return __builtin_bit_cast(float, r);
}

/* Half `i` of `at`, read through the constant address space, which the compiler reads with the scalar unit when the
 * address is the same for the whole wave. `REASONED`, on the premise that the scalar cache is invalidated at every
 * dispatch (the LLVM AMDGPU memory model for gfx6-9) and does not see this launch's own stores: a caller reads through
 * it only what the launch before wrote, and its door refuses an output that overlaps it. `MEASURED`: deltanet's
 * positions decoded with `conved` rewritten by a kernel between steps are byte-identical to its rows kernel over the same
 * positions (test/src_gemv_27b_bench.cpp's positions case). */
static __device__ inline float amd_rocm_base__zzpackage_scalar_half(const uint16_t* at, uint32_t i) {
    const uint32_t word = ((const __attribute__((address_space(4))) uint32_t*)(const void*)at)[i / 2u];
    return nn__silicon__half_to_float((uint16_t)(i % 2u != 0u ? word >> 16 : word & 0xFFFFu));
}
/* `at` again, at an offset of zero the compiler cannot see through: reads through it are its own, so the compiler does
 * not keep an earlier pass's values of the same memory alive until a later one needs them — 128 registers a lane for
 * `k`, beside the column's 128, and the kernel spilled. */
static __device__ inline const uint16_t* amd_rocm_base__zzpackage_afresh(const uint16_t* at) {
    uint32_t none = 0u;
    __asm__ volatile("" : "+s"(none));
    return at + none;
}
/* ══ ⭐ nn's ORDER OVER A HEAD OF 128 (NN-290's 1a, ⚖ 2026-12-18 "go with P=64") ══════════════════════════════════════
 * nn's reductions (▶ nn's `nn__reduce__zzpackage_partials`): a vector's 4-byte units dealt round-robin to 64 partials, each
 * a fused multiply-add chain from +0, then the fixed halving tree. Over 128 halves a unit is two elements, so partial `p`
 * is unit `p` — fma(x₂ₚ₊₁², fma(x₂ₚ², +0)) — one a lane of a wave; over 128 floats a unit is one term, so partial `p` is
 * terms `p` and `p + 64`, and a lane holding all of them makes the tree itself. Every sum and product is said as nn says
 * it (`nn_base__float__add`, `…multiply`, `…multiply_add`), never left to the compiler's contraction. */
/* The halving tree over a wave's 64 partials, partial `l` at lane `l`: the sum, on every lane of the wave. */
static __device__ inline float amd_rocm_base__zzpackage_wave_tree(float partial) {
    const uint32_t l = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    for (uint32_t h = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; h >= 1u; h /= 2u) {
        const float other = __int_as_float(AMD_ROCM_BASE__ZZPACKAGE_SHFL(__float_as_int(partial), (int)(l + h)));
        if (l < h) partial = nn_base__float__add(partial, other);
        if (h == 1u) break;
    }
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, partial), 0));
}
/* The squares of 128 halves, a lane of each wave its unit `l` — the two halves it holds, `x0` and `x1`: the sum, nn's, on
 *   every lane. */
static __device__ inline float amd_rocm_base__zzpackage_unit_squares(float x0, float x1) {
    return amd_rocm_base__zzpackage_wave_tree(nn_base__float__multiply_add(x1, x1, nn_base__float__multiply_add(x0, x0, 0.0f)));
}
/* ...of the 128 halves at `v` (on 4 bytes), read a unit a lane. */
static __device__ inline float amd_rocm_base__zzpackage_squares128_1a(const uint16_t* v) {
    const uint32_t l = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t word = ((const uint32_t*)(const void*)v)[l];
    return amd_rocm_base__zzpackage_unit_squares(nn__silicon__half_to_float((uint16_t)(word & 0xFFFFu)),
                                                 nn__silicon__half_to_float((uint16_t)(word >> 16)));
}
/* ...made by one lane alone, the 64 units its partials and the tree in its registers: the same float as the wave's. */
static __device__ inline float amd_rocm_base__zzpackage_row_squares128_1a(const uint16_t* v) {
    const uint32_t* words = (const uint32_t*)(const void*)v;
    float p[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t a = words[i], b = words[i + 32u];
        const float a0 = nn__silicon__half_to_float((uint16_t)(a & 0xFFFFu)), a1 = nn__silicon__half_to_float((uint16_t)(a >> 16));
        const float b0 = nn__silicon__half_to_float((uint16_t)(b & 0xFFFFu)), b1 = nn__silicon__half_to_float((uint16_t)(b >> 16));
        p[i] = nn_base__float__add(nn_base__float__multiply_add(a1, a1, nn_base__float__multiply_add(a0, a0, 0.0f)),
                                   nn_base__float__multiply_add(b1, b1, nn_base__float__multiply_add(b0, b0, 0.0f)));
    }
#pragma unroll
    for (uint32_t h = 16u; h >= 1u; h /= 2u) {
#pragma unroll
        for (uint32_t i = 0u; i < h; ++i) p[i] = nn_base__float__add(p[i], p[i + h]);
        if (h == 1u) break;
    }
    return p[0];
}
/* A column's sum over its 128 float terms, the lane alone: partial `p` the terms `p` and `p + 64`, the tree. `SCALED` false:
 *   term `i` is fma(col_i, h_i, ·) — Sᵀk, Sᵀq; true: fma(col_i · h_i rounded, scale, ·) — KDA's Sᵀk with `inv_k`. `h` is read
 *   by the scalar unit (▶ `zzpackage_scalar_half`). */
template <bool SCALED>
static __device__ __forceinline__ float amd_rocm_base__zzpackage_column128_1a(const float* col, const uint16_t* h, float scale) {
    float p[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        float pair[2];
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t a = i + 32u * s, b = a + 64u;
            const float ha = amd_rocm_base__zzpackage_scalar_half(h, a), hb = amd_rocm_base__zzpackage_scalar_half(h, b);
            pair[s] = SCALED ? nn_base__float__multiply_add(nn_base__float__multiply(col[b], hb), scale,
                                                            nn_base__float__multiply_add(nn_base__float__multiply(col[a], ha), scale, 0.0f))
                             : nn_base__float__multiply_add(col[b], hb, nn_base__float__multiply_add(col[a], ha, 0.0f));
        }
        p[i] = nn_base__float__add(pair[0], pair[1]);
    }
#pragma unroll
    for (uint32_t h2 = 16u; h2 >= 1u; h2 /= 2u) {
#pragma unroll
        for (uint32_t i = 0u; i < h2; ++i) p[i] = nn_base__float__add(p[i], p[i + h2]);
        if (h2 == 1u) break;
    }
    return p[0];
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_KERNELS_CUH */
