#ifndef SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL2_BASE_OVERRIDES_KERNELS_CUH
#define SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL2_BASE_OVERRIDES_KERNELS_CUH
/* ══ ⭐⭐ THE KERNELS OF THIS FAMILY'S OVERRIDES — OpenCL C, IN nn's PROGRAM ══════════════════════════════════
 * `scripts/opencl_kernel_source.py` preprocesses this after nn's bodies into the one program the family compiles, so
 * a kernel here may use everything nn's are written with — the level tables, the half conversions, the overflow
 * word. The host side that launches them, and falls back to nn's generic door for whatever they do not cover, is
 * `nn.cuh` beside this. ⛳ OpenCL C only: a C++ compiler reading the family's host side never sees it.
 *
 * What they do that nn's generic bodies do not (▶ `measurements/2026-10-01_opencl_vs_rocm_where_the_gap_is.md`):
 *   · A SUB-GROUP A ROW. A work-group of 256 is its sub-groups (64 lanes each on the MI50), each taking a row at a
 *     time. The GEMV doors' row is nn's order — its units dealt to the partials, a lane each (several where the
 *     sub-group is narrower), `x` permuted in local memory once a work-group, the tree in the lanes and local memory
 *     (▶ `khronos_opencl2_base__gemv_units`). nn's generic body is a work-group a row, a barrier a row.
 *   · THE ROTATION A BUTTERFLY, a 512-block a work-group in local memory — O(b log b) where the generic body sums
 *     each output directly.
 * The arithmetic is the generic bodies': fp32 sums of level · x, the row's scale once, a half rounded once; only the
 * order of the float sum differs. ⛳ `cl_khr_subgroups` is OpenCL 2.0's — `MEASURED`, `clinfo` lists it for the MI50 —
 * and the reduction is all these take from it: OpenCL 2.0 has no sub-group shuffle, so the rotation stays in local
 * memory. */
/* ⛔ ONLY WHERE THE DEVICE HAS SUB-GROUPS. The family is the path for older and smaller cards — an Intel iGPU among them —
 *   and a driver without `cl_khr_subgroups` must still build nn's program: there these kernels are left out, the host
 *   side finds them missing (`nn.cuh`) and every call takes nn's generic door. A sub-group's width is not assumed
 *   either: 64 on the MI50, 8 to 32 on Intel's, and a work-group simply takes as many rows as it has sub-groups. */
#if defined(__OPENCL_C_VERSION__) && defined(cl_khr_subgroups)
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_COLS_MAX   8192u     /* the widest `x` a work-group holds: 16 KB of halves */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK  512u

static inline float khronos_opencl2_base__zzprivate_scale(__global const uint8_t* scales, uint64_t r) {
    return nn__silicon__half_to_float((uint16_t)((uint32_t)scales[r * 2ul] | ((uint32_t)scales[r * 2ul + 1ul] << 8)));
}

/* ⛳ A KERNEL'S GROUPS (`nn__matrix_groups`, passed by value) ARE READ FROM LOCAL MEMORY, copied there once a
 *   work-group: a group picked by a number computed on the card — a row's, a pair's — made the compiler copy the whole
 *   argument into each lane's private memory and read it back from there for every pair, 496 bytes of scratch a lane
 *   (`MEASURED`, ROCm's clang for gfx906 — measurements/2026-11-24_nn207_inkling2_rates_node03.md ㉒). The copy is
 *   ordered before its readers by the work-group's first barrier. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUPS_LOCAL

/* The row this sub-group takes first, and the stride to its next. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_FIRST_ROW  ((uint64_t)get_group_id(0) * get_num_sub_groups() + get_sub_group_id())
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROW_STRIDE ((uint64_t)get_num_groups(0) * get_num_sub_groups())

/* ⭐⭐ THE GEMV DOORS IN nn's ORDER — UNIT PARTIALS (NN-290 ①, ⚖ 2026-12-18 *"go with P=64"*) ════════════════════════════
 * `nn__vector__matrix_multiply_vector_tq_tqfp16_fp16`, its grouped door (one `x`) and the weighted sum of one group (`w` not 0:
 * `out[r] = residual[r] + fma(dot·scale, w[out_at[0]], +0)`): a row's 4-byte units of codes (8 columns at 4 bits, 4 at 8, 2
 * at 16) dealt round-robin to `NN__REDUCE__PARTIALS` partials — unit u to partial u mod P — each a chain of fused
 * multiply-adds from +0 over its units in order, a unit's columns in column order; the fixed halving tree; × the row's
 * scale; one half — nn's bytes (▶ `nn__turboquant__zzpackage_row_dot`).
 * A sub-group a row: its `W` lanes (64 on the MI50, 8 to 32 on Intel's) each the partials p = lane + q·W, q < P / W (lanes
 *   past P idle where W > P). `x` staged in local memory once a work-group, permuted into the order the lanes read it — for
 *   each step and each pair of a unit's columns, the P partials' pairs side by side, a word each — inside the call.
 * The tree: its strides of W and wider inside a lane (partial q + h/W), the narrower across lanes through local memory —
 *   OpenCL 2.0's sub-groups have no shuffle — each step a sub-group barrier. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_UNITS_MOST  64u   /* the most partials the kernel's rooms hold (▶ nn.cuh's check of nn's P) */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_UNITS_GROUP 256u  /* the work-group: nn.cuh's KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_UNITS_WORDS (KHRONOS_OPENCL2_BASE__ZZPRIVATE_COLS_MAX / 2u + 4u * KHRONOS_OPENCL2_BASE__ZZPRIVATE_UNITS_MOST)
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_UNITS_HELD  8u    /* partials a lane at the most: 64 / 8, an Intel sub-group of 8 */
__kernel void khronos_opencl2_base__gemv_units(ulong out__address, nn__matrix_groups g, ulong x__address, ulong w__address,
                                               ulong residual__address, uint64_t cols, ulong over__address) {
    __global uint16_t* out = (__global uint16_t*)out__address;
    __global const uint16_t* w = (__global const uint16_t*)w__address;
    __global const uint16_t* residual = (__global const uint16_t*)residual__address;
    __global unsigned int* over = (__global unsigned int*)over__address;
    __local uint32_t xs[KHRONOS_OPENCL2_BASE__ZZPRIVATE_UNITS_WORDS];
    __local float lev4[16];
    __local float lev8[256];
    __local float tree[KHRONOS_OPENCL2_BASE__ZZPRIVATE_UNITS_GROUP];
    __local nn__matrix_groups lg;                      /* ▶ KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUPS_LOCAL */
    const uint32_t lid = (uint32_t)get_local_id(0), lsz = (uint32_t)get_local_size(0);
    if (lid == 0u) lg = g;
    const uint16_t* t4 = nn_base__turboquant__levels(4u);
    const uint16_t* t8 = nn_base__turboquant__levels(8u);
    for (uint32_t i = lid; i < 16u; i += lsz) lev4[i] = nn__silicon__half_to_float(t4[i]);
    for (uint32_t i = lid; i < 256u; i += lsz) lev8[i] = nn__silicon__half_to_float(t8[i]);
    const uint32_t d = (uint32_t)g.d[0], per = 32u / d, pairs = per / 2u, P = nn_base__reduce__partials_count();
    const uint64_t units = cols / per, steps = (units + P - 1u) / P;
    __global const uint32_t* xw = (__global const uint32_t*)x__address;
    for (uint64_t e = lid; e < steps * pairs * P; e += lsz) {
        const uint64_t p = e % P, k = (e / P) % pairs, st = e / P / pairs, u = st * P + p;
        xs[e] = u < units ? xw[(u * per) / 2u + k] : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint32_t lane = (uint32_t)get_sub_group_local_id(), W = (uint32_t)get_sub_group_size();
    const uint32_t held = P > W ? P / W : 1u;
    __local float* mine = tree + get_sub_group_id() * W;
    uint64_t total = 0ul;
    for (uint64_t i = 0ul; i < lg.count; ++i) total += lg.rows[i];
    for (uint64_t t = KHRONOS_OPENCL2_BASE__ZZPRIVATE_FIRST_ROW; t < total; t += KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROW_STRIDE) {
        uint64_t i = 0ul, r = t;
        while (r >= lg.rows[i]) { r -= lg.rows[i]; ++i; }
        __global const uint32_t* row = (__global const uint32_t*)((__global const uint8_t*)lg.codes[i] + r * (cols * d / 8u));
        float acc[KHRONOS_OPENCL2_BASE__ZZPRIVATE_UNITS_HELD];
        for (uint32_t q = 0u; q < held; ++q) acc[q] = 0.0f;
        for (uint64_t st = 0ul; st < steps; ++st)
            for (uint32_t q = 0u; q < held; ++q) {
                const uint32_t p = lane + q * W;
                const uint64_t u = st * P + p;
                if (p >= P || u >= units) continue;
                const uint32_t word = row[u];
                __local const uint32_t* xp = xs + (st * pairs) * P + p;   /* pair k at xp[k · P] */
                for (uint32_t c = 0u; c < per; ++c) {
                    const uint32_t xv = xp[(c / 2u) * P];
                    const float x = nn__silicon__half_to_float((uint16_t)(c % 2u == 0u ? (xv & 0xFFFFu) : (xv >> 16)));
                    const float level = d == 4u ? lev4[(word >> (4u * c)) & 0xFu]
                                      : d == 8u ? lev8[(word >> (8u * c)) & 0xFFu]
                                                : nn__silicon__half_to_float((uint16_t)(c == 0u ? (word & 0xFFFFu) : (word >> 16)));
                    acc[q] = nn_base__float__multiply_add(level, x, acc[q]);
                }
            }
        /* the tree: strides of W and wider inside the lane, then across the lanes */
        for (uint32_t h = P / 2u; h >= W && h >= 1u; h /= 2u) {
            for (uint32_t q = 0u; q < h / W; ++q) acc[q] = nn_base__float__add(acc[q], acc[q + h / W]);
            if (h == 1u) break;
        }
        for (uint32_t h = (W < P ? W : P) / 2u; h >= 1u; h /= 2u) {
            mine[lane] = acc[0];
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            if (lane < h) acc[0] = nn_base__float__add(acc[0], mine[lane + h]);
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0u) {
            const float scale = d == 16u ? 1.0f : khronos_opencl2_base__zzprivate_scale((__global const uint8_t*)lg.luts[i], r);
            const float value = acc[0] * scale;
            if (w == 0) {
                out[lg.out_at[i] + r] = nn_base__half__from_float(value, over);
            } else {
                const float part = nn_base__float__multiply_add(value, nn__silicon__half_to_float(w[lg.out_at[i]]), 0.0f);
                out[r] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(residual[r]), part), over);
            }
        }
    }
}

/* The ladder's blocks of a row of `n`: how many, and block `b`'s size and (`*at`) start — a 512 of the row's whole ones,
 * else the 256 the rest holds, else its 128. */
static inline uint64_t khronos_opencl2_base__zzprivate_ladder_units(uint64_t length) {
    const uint64_t whole = length / KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK, rest = length - whole * KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK;
    return whole + (rest >= 256u ? 1u : 0u) + (rest % 256u != 0u ? 1u : 0u);
}
static inline uint32_t khronos_opencl2_base__zzprivate_ladder_block(uint64_t length, uint64_t b, uint64_t* at) {
    const uint64_t whole = length / KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK, rest = length - whole * KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK;
    *at = b < whole ? b * KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK : whole * KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK + (b == whole ? 0u : 256u);
    return b < whole ? KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK : (b == whole && rest >= 256u) ? 256u : 128u;
}
/* One block of `size` at `at` rotated by the work-group, `out` apart from `in`, the first `size` signs. */
static inline void khronos_opencl2_base__zzprivate_rotate_block(__global uint16_t* out, __global const uint16_t* in,
                                                               __global const uint16_t* sign, uint64_t at, uint32_t size,
                                                               __local float* vector, __global unsigned int* overflowed) {
    const uint32_t lid = (uint32_t)get_local_id(0), lsz = (uint32_t)get_local_size(0);
    const float inv = 1.0f / nn__silicon__sqrtf((float)size);
    for (uint32_t e = lid; e < size; e += lsz)
        vector[e] = nn__silicon__half_to_float(in[at + e]) * nn__silicon__half_to_float(sign[e]);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint32_t h = 1u; h < size; h <<= 1) {
        for (uint32_t k = lid; k < size / 2u; k += lsz) {
            const uint32_t i = (k / h) * 2u * h + (k % h), j = i + h;
            const float a = vector[i], b = vector[j];
            vector[i] = a + b;
            vector[j] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (uint32_t e = lid; e < size; e += lsz)
        out[at + e] = nn_base__half__from_float(vector[e] * inv, overflowed);
    barrier(CLK_LOCAL_MEM_FENCE);
}
/* ⭐ `nn__vector__hadamard_rotate`, `out` apart from `in`: `out = H·(S ⊙ in) / √b` a block, the signs afresh at each — the blocks
 * nn's door rotates a row of `n` in: its 512-blocks, then a 256 when that much is left, then a 128 (2,304: four 512s and
 * a 256). A work-group a block; each stage pairs elements `h` apart in local memory, a barrier between. */
__kernel void khronos_opencl2_base__rotate(ulong out__address, ulong in__address, ulong sign__address, uint64_t n,
                                      ulong over__address) {
    __local float v[KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK];
    for (uint64_t blk = get_group_id(0); blk < khronos_opencl2_base__zzprivate_ladder_units(n); blk += get_num_groups(0)) {
        uint64_t at = 0u;
        const uint32_t size = khronos_opencl2_base__zzprivate_ladder_block(n, blk, &at);
        khronos_opencl2_base__zzprivate_rotate_block((__global uint16_t*)out__address, (__global const uint16_t*)in__address,
                                                     (__global const uint16_t*)sign__address, at, size, v, (__global unsigned int*)over__address);
    }
}

/* ⭐ `nn__matrix__hadamard_ladder`, `out` apart from `in`: each of `rows` rows of `cols` rotated as `nn__vector__hadamard_rotate` rotates a
 * row — the experts' activations, a pick a row — a work-group a block of a row, in one launch. */
__kernel void khronos_opencl2_base__rotate_rows(ulong out__address, ulong in__address, ulong sign__address, uint64_t cols,
                                           uint64_t rows, ulong over__address) {
    __local float v[KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK];
    const uint64_t per = khronos_opencl2_base__zzprivate_ladder_units(cols);
    for (uint64_t u = get_group_id(0); u < rows * per; u += get_num_groups(0)) {
        const uint64_t row = u / per;
        uint64_t at = 0u;
        const uint32_t size = khronos_opencl2_base__zzprivate_ladder_block(cols, u - row * per, &at);
        khronos_opencl2_base__zzprivate_rotate_block((__global uint16_t*)out__address + row * cols,
                                                     (__global const uint16_t*)in__address + row * cols,
                                                     (__global const uint16_t*)sign__address, at, size, v, (__global unsigned int*)over__address);
    }
}

/* ⭐ A ROW'S NORM AS nn's `rmsnorm` MAKES IT — lane `l`'s squares of elements `l`, `l + lanes`, … in order, the
 *   work-group's sum — with every element a lane takes asked of memory at once, `HELD` at most, where nn's loop asks for
 *   one, waits, and asks for the next: the same sum, so nn's bits. `held` keeps the row's elements, as floats, for the
 *   caller. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_NORM_HELD  16u      /* a lane's elements of a row: 256 · 16 = 4,096 wide */
static inline float khronos_opencl2_base__zzprivate_norm_scale(__global const uint16_t* values, uint64_t length, float epsilon, float* held) {
    const uint32_t lid = (uint32_t)get_local_id(0), lsz = (uint32_t)get_local_size(0);
#pragma unroll
    for (uint32_t k = 0u; k < KHRONOS_OPENCL2_BASE__ZZPRIVATE_NORM_HELD; ++k) {
        const uint64_t i = lid + (uint64_t)k * lsz;
        held[k] = i < length ? nn__silicon__half_to_float(values[i]) : 0.0f;
    }
    float part = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < KHRONOS_OPENCL2_BASE__ZZPRIVATE_NORM_HELD; ++k)
        if (lid + (uint64_t)k * lsz < length) part += held[k] * held[k];
    return 1.0f / nn__silicon__sqrtf(work_group_reduce_add(part) / (float)length + epsilon);
}

/* ⭐ `nn__vector__rmsnorm_hadamard_rotate` (`rows` 1) AND `nn__vector__rmsnorm_pair_hadamard_rotate` (`rows` 2, `y` the second row): each row of `n` normed as nn's
 *   `rmsnorm` norms it into `o`, a row after the other, and the `rows · n` halves rotated as this family's
 *   `nn__vector__hadamard_rotate` rotates them into `rot`. nn's definition is those two or three doors one after another
 *   (`nn__rmsnorm__zzprivate_rotate_by_two`, `…_pair_rotate_by_three`); this is their arithmetic in one launch, so their
 *   bits. A work-group a block of the rotation, as the rotation's own: each makes the rows' scales — nn's sum, its loads
 *   at once (▶ `zzprivate_norm_scale`) — then norms its block's elements, writes them to `o`, and rotates them. */
__kernel void khronos_opencl2_base__norm_rotate(ulong rot__address, ulong o__address, ulong x__address, ulong y__address, ulong w__address,
                                           ulong sign__address, uint64_t n, uint64_t rows, float eps, ulong over__address) {
    __global uint16_t* rot = (__global uint16_t*)rot__address;
    __global uint16_t* o = (__global uint16_t*)o__address;
    __global const uint16_t* x = (__global const uint16_t*)x__address;
    __global const uint16_t* y = (__global const uint16_t*)y__address;
    __global const uint16_t* w = (__global const uint16_t*)w__address;
    __global const uint16_t* sign = (__global const uint16_t*)sign__address;
    __global unsigned int* over = (__global unsigned int*)over__address;
    __local float v[KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROT_BLOCK];
    const uint32_t lid = (uint32_t)get_local_id(0), lsz = (uint32_t)get_local_size(0);
    float held[KHRONOS_OPENCL2_BASE__ZZPRIVATE_NORM_HELD];
    const float scale_x = khronos_opencl2_base__zzprivate_norm_scale(x, n, eps, held);
    const float scale_y = rows > 1u ? khronos_opencl2_base__zzprivate_norm_scale(y, n, eps, held) : 0.0f;
    const uint64_t m = rows * n;
    for (uint64_t blk = get_group_id(0); blk < khronos_opencl2_base__zzprivate_ladder_units(m); blk += get_num_groups(0)) {
        uint64_t at = 0u;
        const uint32_t size = khronos_opencl2_base__zzprivate_ladder_block(m, blk, &at);
        const float inv = 1.0f / nn__silicon__sqrtf((float)size);
        for (uint32_t e = lid; e < size; e += lsz) {
            const uint64_t i = at + e;
            const bool second = i >= n;
            const uint64_t c = second ? i - n : i;
            const uint16_t h = nn_base__half__from_float((nn__silicon__half_to_float(second ? y[c] : x[c]) * (second ? scale_y : scale_x))
                                                          * nn__silicon__half_to_float(w[c]), over);
            o[i] = h;
            v[e] = nn__silicon__half_to_float(h) * nn__silicon__half_to_float(sign[e]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint32_t h = 1u; h < size; h <<= 1) {
            for (uint32_t k = lid; k < size / 2u; k += lsz) {
                const uint32_t i = (k / h) * 2u * h + (k % h), j = i + h;
                const float a = v[i], b = v[j];
                v[i] = a + b;
                v[j] = a - b;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint32_t e = lid; e < size; e += lsz) rot[at + e] = nn_base__half__from_float(v[e] * inv, over);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/* ⭐ `nn__vector__attention_states` — a learned query's mix: a work-group a slice of a query's row. Each makes the query's scores
 *   whole: its lanes hold `HELD` groups of 8 halves of the query and of the current, read at once with every stored
 *   state's; the current's squares and each state's score summed over a lane's groups in order, then over the
 *   work-group in one pass for all of them — each sub-group's sum, then the sub-groups' in order through local memory,
 *   one barrier, where nn's body takes a work-group's sum for each — and the current's score after its norm the same
 *   way; the softmax in nn's order (the stored states, then the current). Then it weighs its slice of the row: the
 *   states read again there. A rounding to a half is the card's own conversion (to nearest, ties to even, as nn's). Within
 *   the bench's bound of nn's host body: its sums are another order's. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_HELD    2u      /* groups of 8 a lane holds: 256 · 2 · 8 = 4,096 wide */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST    8u      /* nn's `NN__ATTENTION__STATES_MAX` */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_SUBGROUPS      64u     /* sub-groups a work-group of 256 is cut into, at the most */
static inline float khronos_opencl2_base__zzprivate_dot8(uint4 first, uint4 second, float c) {
    const uint as[4] = { first.x, first.y, first.z, first.w }, bs[4] = { second.x, second.y, second.z, second.w };
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        c += nn__silicon__half_to_float((uint16_t)(as[k] & 0xFFFFu)) * nn__silicon__half_to_float((uint16_t)(bs[k] & 0xFFFFu));
        c += nn__silicon__half_to_float((uint16_t)(as[k] >> 16)) * nn__silicon__half_to_float((uint16_t)(bs[k] >> 16));
    }
    return c;
}
/* A float as a half by the card's conversion; where a finite float became an infinity, the fault word raised by nn's. */
static inline uint khronos_opencl2_base__zzprivate_half(float f, __global unsigned int* overflowed) {
    ushort h = 0u;
    vstore_half_rte(f, 0, (half*)&h);
    if ((h & 0x7FFFu) == 0x7C00u && isfinite(f)) (void)nn_base__half__from_float(f, overflowed);
    return (uint)h;
}
/* Eight halves times `gain`, each rounded to a half as a stored state is. */
static inline uint4 khronos_opencl2_base__zzprivate_normed8(uint4 values, float gain, __global unsigned int* overflowed) {
    const uint xs[4] = { values.x, values.y, values.z, values.w };
    uint out[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k)
        out[k] = khronos_opencl2_base__zzprivate_half(nn__silicon__half_to_float((uint16_t)(xs[k] & 0xFFFFu)) * gain, overflowed)
               | (khronos_opencl2_base__zzprivate_half(nn__silicon__half_to_float((uint16_t)(xs[k] >> 16)) * gain, overflowed) << 16);
    return (uint4)(out[0], out[1], out[2], out[3]);
}
/* `n` sums over the work-group, every lane handed each: a sub-group's sum, then the sub-groups' in order. */
static inline void khronos_opencl2_base__zzprivate_sums(float* v, uint32_t n, __local float (*parts)[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST + 1u]) {
    const uint32_t sg = (uint32_t)get_sub_group_id(), sgs = (uint32_t)get_num_sub_groups();
#pragma unroll
    for (uint32_t t = 0u; t < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST + 1u; ++t) {
        const float r = sub_group_reduce_add(t < n ? v[t] : 0.0f);
        if (t < n && get_sub_group_local_id() == 0u) parts[sg][t] = r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
    for (uint32_t t = 0u; t < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST + 1u; ++t)
        if (t < n) {
            float total = 0.0f;
            for (uint32_t k = 0u; k < sgs; ++k) total += parts[k][t];
            v[t] = total;
        }
    barrier(CLK_LOCAL_MEM_FENCE);                           /* `parts` free for the next sums */
}
__kernel void khronos_opencl2_base__attention_states(ulong o__address, ulong q__address, ulong states__address, ulong current__address,
                                                uint64_t queries, uint64_t width, uint64_t rows, uint64_t with_current, uint64_t slices,
                                                float eps, ulong over__address) {
    __global unsigned int* over = (__global unsigned int*)over__address;
    __local float parts[KHRONOS_OPENCL2_BASE__ZZPRIVATE_SUBGROUPS][KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST + 1u];
    const uint32_t lid = (uint32_t)get_local_id(0), lsz = (uint32_t)get_local_size(0);
    const uint32_t groups = (uint32_t)(width / 8u), stored = (uint32_t)rows, per = (groups + (uint32_t)slices - 1u) / (uint32_t)slices;
    const bool has_current = with_current != 0u;
    const uint4 none = (uint4)(0u);
    const float scale = 1.0f / nn__silicon__sqrtf((float)width);
    __global const uint4* states = (__global const uint4*)states__address;
    __global const uint4* cr = (__global const uint4*)(has_current ? current__address : q__address);   /* a row either way */
    for (uint64_t task = get_group_id(0); task < queries * slices; task += get_num_groups(0)) {
        const uint64_t h = task / slices;
        const uint32_t g0 = (uint32_t)(task - h * slices) * per, g1 = g0 + per < groups ? g0 + per : groups;
        __global const uint4* qr = (__global const uint4*)q__address + h * groups;
        uint4 qk[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_HELD], ck[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_HELD];
        uint4 sk[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_HELD][KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST];
#pragma unroll
        for (uint32_t k = 0u; k < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_HELD; ++k) {
            const uint32_t g = lid + k * lsz;
            const bool in = g < groups;
            const uint32_t at = in ? g : 0u;
            qk[k] = qr[at];
            ck[k] = cr[at];
#pragma unroll
            for (uint32_t t = 0u; t < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST; ++t)
                sk[k][t] = states[(uint64_t)(t < stored ? t : 0u) * groups + at];
            if (!in) qk[k] = none;
            if (!in || !has_current) ck[k] = none;
        }
        float v[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST + 1u];        /* every stored state's score, then the squares */
#pragma unroll
        for (uint32_t t = 0u; t < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST; ++t) {
            float score = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_HELD; ++k) score = khronos_opencl2_base__zzprivate_dot8(qk[k], sk[k][t], score);
            v[t] = score;
        }
        float squares = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_HELD; ++k) squares = khronos_opencl2_base__zzprivate_dot8(ck[k], ck[k], squares);
#pragma unroll
        for (uint32_t t = 0u; t <= KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST; ++t) if (t == stored) v[t] = squares;
        khronos_opencl2_base__zzprivate_sums(v, stored + 1u, parts);
        float gain = 0.0f, mine[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST + 1u];
        mine[0] = 0.0f;
        if (has_current) {
            float total_squares = 0.0f;
#pragma unroll
            for (uint32_t t = 0u; t <= KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST; ++t) if (t == stored) total_squares = v[t];
            gain = 1.0f / nn__silicon__sqrtf(total_squares / (float)width + eps);
#pragma unroll
            for (uint32_t k = 0u; k < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_HELD; ++k)
                mine[0] = khronos_opencl2_base__zzprivate_dot8(qk[k], khronos_opencl2_base__zzprivate_normed8(ck[k], gain, over), mine[0]);
            khronos_opencl2_base__zzprivate_sums(mine, 1u, parts);
        }
        float top = -INFINITY, total = 0.0f;
#pragma unroll
        for (uint32_t t = 0u; t < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST; ++t)
            if (t < stored) { v[t] *= scale; if (v[t] > top) top = v[t]; }
        if (has_current) { mine[0] *= scale; if (mine[0] > top) top = mine[0]; }
#pragma unroll
        for (uint32_t t = 0u; t < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST; ++t)
            if (t < stored) { v[t] = nn__silicon__expf(v[t] - top); total += v[t]; }
        if (has_current) { mine[0] = nn__silicon__expf(mine[0] - top); total += mine[0]; }
        __global uint4* orow = (__global uint4*)o__address + h * groups;
        for (uint32_t g = g0 + lid; g < g1; g += lsz) {
            float sum[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
            for (uint32_t t = 0u; t < KHRONOS_OPENCL2_BASE__ZZPRIVATE_STATES_MOST; ++t)
                if (t < stored) {
                    const uint4 sv = states[(uint64_t)t * groups + g];
                    const uint ss[4] = { sv.x, sv.y, sv.z, sv.w };
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        sum[2u * e]      += v[t] * nn__silicon__half_to_float((uint16_t)(ss[e] & 0xFFFFu));
                        sum[2u * e + 1u] += v[t] * nn__silicon__half_to_float((uint16_t)(ss[e] >> 16));
                    }
                }
            if (has_current) {
                const uint4 cv = khronos_opencl2_base__zzprivate_normed8(cr[g], gain, over);
                const uint cs[4] = { cv.x, cv.y, cv.z, cv.w };
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    sum[2u * e]      += mine[0] * nn__silicon__half_to_float((uint16_t)(cs[e] & 0xFFFFu));
                    sum[2u * e + 1u] += mine[0] * nn__silicon__half_to_float((uint16_t)(cs[e] >> 16));
                }
            }
            uint out[4];
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e)
                out[e] = khronos_opencl2_base__zzprivate_half(sum[2u * e] / total, over)
                       | (khronos_opencl2_base__zzprivate_half(sum[2u * e + 1u] / total, over) << 16);
            orow[g] = (uint4)(out[0], out[1], out[2], out[3]);
        }
    }
}

/* ⭐ `nn__vector__attention_score` — a work-item a (query head, position): the dot nn's body makes for that position, two
 * halves a step through `dot2` in the head's order (`nn__attention__zzprivate_dots` at a span of one), so every score is
 * nn's to the bit. nn's body gives an item a tile of 8 positions, the query heads of a kv head beside it — at Inkling 2's
 * 24 heads over ~50 positions 144 items each walking 8 rows, `MEASURED` (rocprof, ⑳) 103 µs a call; here 8 times the
 * items, each one row. */
__kernel void khronos_opencl2_base__scores_grouped(ulong p__address, ulong q__address, ulong k__address, uint64_t q_heads,
                                                   uint64_t kv_heads, uint64_t head_dim, uint64_t length) {
    __global float* p = (__global float*)p__address;
    __global const uint16_t* q = (__global const uint16_t*)q__address;
    __global const uint16_t* k = (__global const uint16_t*)k__address;
    const uint64_t group = q_heads / kv_heads, row = kv_heads * head_dim;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dim);
    for (uint64_t it = get_global_id(0); it < q_heads * length; it += get_global_size(0)) {
        const uint64_t h = it / length, t = it - h * length, g = h / group;
        __global const uint16_t* qh = q + h * head_dim;
        __global const uint16_t* kh = k + g * head_dim;
        float dot = 0.0f;
        if (head_dim % 2u == 0u && row % 2u == 0u && (q__address + 2u * h * head_dim) % 4u == 0u && (k__address + 2u * g * head_dim) % 4u == 0u) {
            __global const uint32_t* q2 = (__global const uint32_t*)qh;
            __global const uint32_t* k2 = (__global const uint32_t*)kh;
            for (uint64_t e = 0u; e < head_dim / 2u; ++e) dot = nn__silicon__dot2(q2[e], k2[(t * row) / 2u + e], dot);
        } else {
            for (uint64_t e = 0u; e < head_dim; ++e)
                dot += nn__silicon__half_to_float(qh[e]) * nn__silicon__half_to_float(kh[t * row + e]);
        }
        p[h * length + t] = dot * scale;
    }
}

/* ⭐ ATTENTION'S TWO RESIDUAL PASSES — nn's generic bodies give a lane a position and sum its whole dot product alone
 *   (the scores), and a lane an element of the head over every position (the mix), a work-group a query head. Here:
 *   · the scores: a SUB-GROUP a position, four in flight, its lanes splitting the head's dimensions, the parts summed
 *     by `sub_group_reduce_add`, which hands every lane the score; the lane that will exponentiate a position writes it,
 *     so no lane reads another's write. The largest score and the sum are the work-group's reductions, as nn's fold is.
 *   · the mix: a lane an element of the head over every position, eight in flight, so a sub-group reads a value row
 *     together and each lane owns what it sums.
 *   nn's products and fp32 sums; only the order of addition differs. Any head width; a sub-group's width is not assumed. */
/* One query head `h`'s weights over `length` positions — the work-group's whole work for it, every lane reaching the
 * work-group's reductions. */
static inline void khronos_opencl2_base__zzprivate_weights_head(__global float* scores, __global float* residual, __global const uint16_t* query,
                                                               __global const uint16_t* key, uint64_t query_heads, uint64_t key_value_heads, uint64_t D,
                                                               uint64_t length, uint64_t h) {
    const uint32_t lane = (uint32_t)get_sub_group_local_id(), lanes = (uint32_t)get_sub_group_size();
    const uint32_t sg = (uint32_t)get_sub_group_id(), sgs = (uint32_t)get_num_sub_groups();
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    const float scale = 1.0f / sqrt((float)D);
    __global const uint16_t* qh = query + h * D;
    __global const uint16_t* kh = key + (h / group) * D;
    __global float* ph = scores + h * length;
    float top = -INFINITY;
    /* the sub-group's key-th position is `sg + key·sgs`; lane `key % lanes` writes its score and later exponentiates it */
    for (uint64_t k0 = 0ul; sg + k0 * sgs < length; k0 += 4ul) {          /* four positions in flight */
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint64_t e = lane; e < D; e += lanes) {
            const float qe = nn__silicon__half_to_float(qh[e]);
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint64_t pos = sg + (k0 + u) * sgs;
                if (pos < length) part[u] += qe * nn__silicon__half_to_float(kh[pos * row + e]);
            }
        }
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint64_t pos = sg + (k0 + u) * sgs;
            const float s = sub_group_reduce_add(part[u]) * scale;
            if (pos < length) {
                if (lane == (uint32_t)((k0 + u) % lanes)) ph[pos] = s;
                top = s > top ? s : top;
            }
        }
    }
    top = work_group_reduce_max(top);
    float sum = 0.0f;
    for (uint64_t key = lane; sg + key * sgs < length; key += lanes) {
        const uint64_t pos = sg + key * sgs;
        const float e = exp(ph[pos] - top);
        ph[pos] = e;
        sum += e;
    }
    sum = work_group_reduce_add(sum);
    if (get_local_id(0) == 0u) {
        residual[h * (D + 2ul)] = top;
        residual[h * (D + 2ul) + 1ul] = sum;
    }
}
__kernel void khronos_opencl2_base__attention_weights(ulong p__address, ulong res__address, ulong q__address, ulong k__address,
                                                 uint64_t q_heads, uint64_t kv_heads, uint64_t D, uint64_t length) {
    for (uint64_t h = get_group_id(0); h < q_heads; h += get_num_groups(0))
        khronos_opencl2_base__zzprivate_weights_head((__global float*)p__address, (__global float*)res__address,
                                                    (__global const uint16_t*)q__address, (__global const uint16_t*)k__address,
                                                    q_heads, kv_heads, D, length, h);
}
/* One query head `h`'s mix over `length` positions into its residual's accumulator. */
static inline void khronos_opencl2_base__zzprivate_mix_head(__global float* residual, __global const float* scores, __global const uint16_t* vector,
                                                           uint64_t query_heads, uint64_t key_value_heads, uint64_t D, uint64_t length, uint64_t h) {
    const uint64_t t = get_local_id(0), lanes = get_local_size(0);
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * D;
    __global const float* ph = scores + h * length;
    __global const uint16_t* vh = vector + (h / group) * D;
    for (uint64_t e = t; e < D; e += lanes) {
        float acc = 0.0f;
        uint64_t pos = 0ul;
        for (; pos + 8ul <= length; pos += 8ul) {
            float w[8], x[8];
            for (uint32_t u = 0u; u < 8u; ++u) { w[u] = ph[pos + u]; x[u] = nn__silicon__half_to_float(vh[(pos + u) * row + e]); }
            for (uint32_t u = 0u; u < 8u; ++u) acc += w[u] * x[u];
        }
        for (; pos < length; ++pos) acc += ph[pos] * nn__silicon__half_to_float(vh[pos * row + e]);
        residual[h * (D + 2ul) + 2ul + e] = acc;
    }
}
__kernel void khronos_opencl2_base__attention_mix(ulong res__address, ulong p__address, ulong v__address, uint64_t q_heads,
                                             uint64_t kv_heads, uint64_t D, uint64_t length) {
    for (uint64_t h = get_group_id(0); h < q_heads; h += get_num_groups(0))
        khronos_opencl2_base__zzprivate_mix_head((__global float*)res__address, (__global const float*)p__address,
                                                (__global const uint16_t*)v__address, q_heads, kv_heads, D, length, h);
}
/* ⭐ THE MANY-ROW RESIDUALS, EVERY ROW IN ONE LAUNCH (NN-237) — nn's `nn__matrix__attention_weights` and `_residual_mix_rows` are
 *   the family's one-row door a row at a time (nn's `gpu/doors.cuh`): a launch a row of the two kernels above, a work-group
 *   a query head. Here a work-group takes a (row, query head) — the same head's body, row `r`'s queries, weights and
 *   residual, `first + r + 1` positions — so each row is the one-row door's to the bit, in one launch. */
__kernel void khronos_opencl2_base__attention_weights_rows(ulong p__address, ulong res__address, ulong q__address, ulong k__address,
                                                      uint64_t q_heads, uint64_t kv_heads, uint64_t D, uint64_t first, uint64_t rows) {
    const uint64_t span = first + rows;
    for (uint64_t b = get_group_id(0); b < rows * q_heads; b += get_num_groups(0)) {
        const uint64_t r = b / q_heads, h = b - r * q_heads;
        khronos_opencl2_base__zzprivate_weights_head((__global float*)p__address + r * q_heads * span,
                                                    (__global float*)res__address + r * q_heads * (D + 2ul),
                                                    (__global const uint16_t*)q__address + r * q_heads * D, (__global const uint16_t*)k__address,
                                                    q_heads, kv_heads, D, first + r + 1ul, h);
    }
}
__kernel void khronos_opencl2_base__attention_mix_rows_residual(ulong res__address, ulong p__address, ulong v__address, uint64_t q_heads,
                                                           uint64_t kv_heads, uint64_t D, uint64_t first, uint64_t rows) {
    const uint64_t span = first + rows;
    for (uint64_t b = get_group_id(0); b < rows * q_heads; b += get_num_groups(0)) {
        const uint64_t r = b / q_heads, h = b - r * q_heads;
        khronos_opencl2_base__zzprivate_mix_head((__global float*)res__address + r * q_heads * (D + 2ul),
                                                (__global const float*)p__address + r * q_heads * span, (__global const uint16_t*)v__address,
                                                q_heads, kv_heads, D, first + r + 1ul, h);
    }
}

/* ⭐ THE `k` LARGEST OF A LONG VECTOR — a vocabulary's logits, for a sampler — amd_rocm6_wave64's `top_k_long` in shape,
 *   one work-group alone. nn's generic body is `k` rounds, each reading every value and asking it whether an earlier round
 *   took it: 20 rounds over 248,320 logits cost the MI50 ~50 ms a token. Here two passes. Every value is a WORD that
 *   orders as nn's rounds pick — its high half the value's order (the two zeros one), its low half the index taken from
 *   all ones, so of equal values the first is the larger word; a NaN is 0 — and the words are distinct.
 *   ① each lane's largest word; the `k`-th largest of the lanes' is a BAR the `k`-th pick reaches — the `k` lanes' words
 *     at or above it are `k` distinct values' words;
 *   ② every word at or above the bar, into local memory; a value below the bar's is passed at once.
 *   Each held word's place is then the count of held words above it, and the first `k` places are nn's `k` rounds' picks,
 *   in its order. Each weight is nn's expression over a sum added in the rounds' order, over the values read from `x`,
 *   so the indices and the weights are nn's to the bit.
 *   ⛳ MORE THAN `HELD` WORDS AT THE BAR — fewer than `k` lanes holding any valid value, and many valid values among them —
 *   and the work-group runs nn's own rounds instead, so the answer never depends on the input, only the time.
 *   ⛳ ONE WORK-GROUP, WAITING FOR ITSELF: the lanes' words, the bar, the held words, the picks' values. No other group. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_LANES 256u     /* the host's `KHRONOS_OPENCL2_BASE__ZZPRIVATE_GROUP` */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_HELD  1024u    /* words the work-group holds at or above the bar */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_MOST  64u      /* nn's `NN__VECTOR__TOP_K_MAX`: this text joins nn's program after its macros */
/* A half's word: its order above, the index taken from all ones below; 0 for a NaN, which no round takes. */
static inline ulong khronos_opencl2_base__zzprivate_top_k_word(uint h, uint i) {
    const uint z = (h & 0x7FFFu) == 0u ? 0u : h;
    const uint order = (z & 0x8000u) != 0u ? (~z & 0xFFFFu) : (z | 0x8000u);
    return (h & 0x7FFFu) > 0x7C00u ? 0ul : ((ulong)order << 32) | (ulong)(0xFFFFFFFFu - i);
}
/* A word's value. */
static inline float khronos_opencl2_base__zzprivate_top_k_value(ulong word) {
    const uint order = (uint)(word >> 32);
    return nn__silicon__half_to_float((uint16_t)((order & 0x8000u) != 0u ? (order & 0x7FFFu) : (~order & 0xFFFFu)));
}
__kernel void khronos_opencl2_base__top_k_long(ulong values__address, uint64_t stride, ulong weights__address, ulong x__address,
                                          uint64_t n, uint64_t k) {
    __global uint64_t* values = (__global uint64_t*)values__address;
    __global uint16_t* weights = (__global uint16_t*)weights__address;
    __global const uint16_t* x = (__global const uint16_t*)x__address;
    __local ulong lane_word[KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_LANES];
    __local ulong held[KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_HELD];
    __local float picked[KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_MOST];
    __local ulong bar;
    __local uint count;
    const uint t = (uint)get_local_id(0), lanes = (uint)get_local_size(0), m = (uint)n;   /* n is under 2^24 here */
    /* ① the lane's largest word */
    ulong mine = 0ul;
    for (uint i = t; i < m; i += lanes) {
        const ulong word = khronos_opencl2_base__zzprivate_top_k_word(x[i], i);
        mine = word > mine ? word : mine;
    }
    lane_word[t] = mine;
    if (t == 0u) { count = 0u; bar = 0ul; }
    barrier(CLK_LOCAL_MEM_FENCE);
    /* the bar: the `k`-th largest of the lanes' words — distinct, so exactly one lane has `k - 1` above it — or 0, every
     * valid value, where fewer than `k` lanes hold one */
    uint above = 0u;
    for (uint j = 0u; j < lanes; ++j) above += lane_word[j] > mine ? 1u : 0u;
    if (mine != 0ul && above == (uint)k - 1u) bar = mine;
    barrier(CLK_LOCAL_MEM_FENCE);
    const ulong floor_word = bar;
    const float floor_v = floor_word != 0ul ? khronos_opencl2_base__zzprivate_top_k_value(floor_word) : -INFINITY;
    /* ② every word at or above the bar: a value below the bar's (or a NaN) passed at once */
    for (uint i = t; i < m; i += lanes) {
        if (!(nn__silicon__half_to_float(x[i]) >= floor_v)) continue;
        const ulong word = khronos_opencl2_base__zzprivate_top_k_word(x[i], i);
        if (word < floor_word) continue;
        const uint at = atomic_inc(&count);
        if (at < KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_HELD) held[at] = word;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint c = count;
    if (c > KHRONOS_OPENCL2_BASE__ZZPRIVATE_TOP_K_HELD) {                     /* the same on every lane: nn's rounds */
        nn_base__vector__top_k_body(values, stride, weights, x, n, k);
        return;
    }
    /* each held word's place among them; the first `k` places are the picks */
    for (uint j = t; j < c; j += lanes) {
        const ulong word = held[j];
        uint place = 0u;
        for (uint q = 0u; q < c; ++q) place += held[q] > word ? 1u : 0u;
        if (place < (uint)k) {
            const uint at = 0xFFFFFFFFu - (uint)word;
            values[place * stride] = (uint64_t)at;
            picked[place] = nn__silicon__half_to_float(x[at]);
        }
    }
    for (uint r = c + t; r < (uint)k; r += lanes) {                      /* fewer valid values than picks: nn's none */
        values[r * stride] = n;
        picked[r] = -INFINITY;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (t < (uint)k) {
        float sum = 0.0f;
        for (uint r = 0u; r < (uint)k; ++r) sum += nn__silicon__expf(picked[r] - picked[0]);
        unsigned int unreported = 0u;                                    /* nn's top_k raises no overflow either */
        weights[t] = nn_base__half__from_float(nn__silicon__expf(picked[t] - picked[0]) / sum, &unreported);
    }
}

#endif /* __OPENCL_C_VERSION__ && cl_khr_subgroups */

/* ══ ⭐⭐ THE EXPERT-MAJOR GEMM IN TILES — a prompt's rows against a matrix, each weight and each row of `x` read once a tile ═
 * The ROCm family's tile, in OpenCL C: a work-group takes 64 matrix rows by `TP` pairs and walks the columns 32 at a
 * time, staging the tile's slice of `x` and of the matrix (its codes decoded to levels, once) in local memory, and each
 * lane sums 4 rows by `PT` pairs from there. Two shapes, as there: 64 by 64 for a matrix many rows read (a dense
 * projection over a chunk), 64 by 16 for the few rows a routed expert gets. A launch is up to twelve matrices
 * (`nn__expert_groups`), each its own tiles.
 * ⛳ THE SLICE IS STAGED AS FLOATS, where ROCm's is packed halves: OpenCL 2.0 has no two-halves dot, so a float tile keeps
 *   the inner loop to plain multiply-adds. 32 columns rather than 64 keep the two tiles near 17 KB, so more than one
 *   work-group fits a compute unit (ROCm measured 33 KB a block as one a unit).
 * ⛳ NO SUB-GROUPS, so it is outside the guard above: a device without them gets it too. The arithmetic is the generic
 *   body's: fp32 sums of level · x, the row's scale once, a half rounded once; only the order of the sum differs. */
#if defined(__OPENCL_C_VERSION__)
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_KT  32u       /* the columns a slice stages */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_XP  68u       /* a staged column of `x`: the tile's pairs, four over so the columns' banks differ */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_WP  68u       /* a staged column of the matrix: its 64 rows, four over */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_TR  64u       /* matrix rows a tile */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_RT  4u        /* of those, a lane's */

static inline void khronos_opencl2_base__zzprivate_tile(nn__expert_groups gate, __global uint16_t* out, __global float* acc,
                                                   __global const uint16_t* values, __global const uint32_t* rows,
                                                   __global const uint16_t* weight, uint64_t cols, __global unsigned int* overflowed,
                                                   const uint32_t TP, const uint32_t PT, __local float* ws, __local float* xs,
                                                   __local float* lev4, __local float* lev8) {
    const uint32_t TR = KHRONOS_OPENCL2_BASE__ZZPRIVATE_TR, RT = KHRONOS_OPENCL2_BASE__ZZPRIVATE_RT;
    const uint32_t KT = KHRONOS_OPENCL2_BASE__ZZPRIVATE_KT, XP = KHRONOS_OPENCL2_BASE__ZZPRIVATE_XP, WP = KHRONOS_OPENCL2_BASE__ZZPRIVATE_WP;
    const uint32_t t = (uint32_t)get_local_id(0), n = (uint32_t)get_local_size(0);
    const uint16_t* t4 = nn_base__turboquant__levels(4u);
    const uint16_t* t8 = nn_base__turboquant__levels(8u);
    for (uint32_t e = t; e < 256u; e += n) { lev8[e] = nn__silicon__half_to_float(t8[e]); if (e < 16u) lev4[e] = nn__silicon__half_to_float(t4[e]); }
    barrier(CLK_LOCAL_MEM_FENCE);
    /* where each matrix's tiles start among the launch's */
    uint64_t first[sizeof gate.pairs / sizeof gate.pairs[0] + 1u];
    first[0] = 0ul;
    for (uint64_t i = 0ul; i < gate.count; ++i)
        first[i + 1u] = first[i] + ((gate.out_rows[i] + TR - 1u) / TR) * ((gate.pairs[i] + TP - 1u) / TP);
    const uint32_t tr = (t / (TP / PT)) * RT, tp = (t % (TP / PT)) * PT;
    for (uint64_t b = get_group_id(0); b < first[gate.count]; b += get_num_groups(0)) {
        uint64_t i = 0ul;
        while (b >= first[i + 1u]) ++i;
        const uint64_t tiles_p = (gate.pairs[i] + TP - 1u) / TP, within = b - first[i];
        const uint64_t r0 = (within / tiles_p) * TR, p0 = (within % tiles_p) * TP;
        const uint32_t d = (uint32_t)gate.d[i], per = 16u / d, mask = (1u << d) - 1u;
        const uint64_t row_bytes = cols * d / 8u;
        __global const uint8_t* codes = (__global const uint8_t*)gate.codes[i];
        __local const float* lev = d == 4u ? lev4 : lev8;
        __global const uint32_t* pr = rows + 2u * gate.pairs_at[i];
        float sum[4][4];
        for (uint32_t a = 0u; a < RT; ++a)
            for (uint32_t q = 0u; q < PT; ++q) sum[a][q] = 0.0f;
        for (uint64_t k0 = 0ul; k0 < cols; k0 += KT) {
            /* `values` two halves a read, converted by the device's own instruction */
            for (uint32_t e = t; e < TP * (KT / 2u); e += n) {
                const uint32_t p = e / (KT / 2u), c = 2u * (e % (KT / 2u));
                const float2 v = p0 + p < gate.pairs[i]
                    ? vload_half2(0, (__global const half*)(values + (uint64_t)pr[2u * (p0 + p)] * cols + k0 + c)) : (float2)(0.0f, 0.0f);
                xs[c * XP + p] = v.x;
                xs[(c + 1u) * XP + p] = v.y;
            }
            /* a lane a 16-bit unit of codes — `per` columns of one row — read once and decoded into all of them */
            const uint32_t units = KT / per;
            for (uint32_t e = t; e < TR * units; e += n) {
                const uint32_t r = e / units, u = e % units;
                const uint32_t unit = r0 + r < gate.out_rows[i]
                    ? ((__global const uint16_t*)(codes + (r0 + r) * row_bytes))[k0 / per + u] : 0u;
                const bool live = r0 + r < gate.out_rows[i];
                for (uint32_t j = 0u; j < per; ++j)
                    ws[(u * per + j) * WP + r] = live ? lev[(unit >> (j * d)) & mask] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            /* the slices are stored a column at a time, so a lane's four rows and its pairs are each one vector read */
            for (uint32_t c = 0u; c < KT; ++c) {
                const float4 wv = vload4(0, ws + c * WP + tr);
                float xv[4];
                if (PT == 4u) { const float4 x4 = vload4(0, xs + c * XP + tp); xv[0] = x4.x; xv[1] = x4.y; xv[2] = x4.z; xv[3] = x4.w; }
                else xv[0] = xs[c * XP + tp];
                for (uint32_t q = 0u; q < PT; ++q) {
                    sum[0][q] = fma(wv.x, xv[q], sum[0][q]);
                    sum[1][q] = fma(wv.y, xv[q], sum[1][q]);
                    sum[2][q] = fma(wv.z, xv[q], sum[2][q]);
                    sum[3][q] = fma(wv.w, xv[q], sum[3][q]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        __global const uint8_t* lut = (__global const uint8_t*)gate.luts[i];
        for (uint32_t a = 0u; a < RT; ++a) {
            const uint64_t r = r0 + tr + a;
            if (r >= gate.out_rows[i]) continue;
            const float scale = nn__silicon__half_to_float((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8)));
            for (uint32_t q = 0u; q < PT; ++q) {
                const uint64_t p = p0 + tp + q;
                if (p >= gate.pairs[i]) continue;
                const uint64_t at = (uint64_t)pr[2u * p + 1u] * gate.out_rows[i] + r;
                const float v = sum[a][q] * scale;
                if (out != 0) (out + gate.out_at[i])[at] = nn_base__half__from_float(v, overflowed);
                else acc[at] += v * nn__silicon__half_to_float(weight[pr[2u * p]]);
            }
        }
    }
}

/* The two shapes: 64 matrix rows by 64 pairs, and by 16 for a routed expert's few. */
__kernel void khronos_opencl2_base__tile_wide(nn__expert_groups g, ulong out__address, ulong acc__address, ulong x__address,
                                         ulong rows__address, ulong w__address, uint64_t cols, ulong over__address) {
    __local float ws[KHRONOS_OPENCL2_BASE__ZZPRIVATE_KT * KHRONOS_OPENCL2_BASE__ZZPRIVATE_WP];
    __local float xs[KHRONOS_OPENCL2_BASE__ZZPRIVATE_KT * KHRONOS_OPENCL2_BASE__ZZPRIVATE_XP];
    __local float lev4[16];
    __local float lev8[256];
    khronos_opencl2_base__zzprivate_tile(g, (__global uint16_t*)out__address, (__global float*)acc__address,
                                    (__global const uint16_t*)x__address, (__global const uint32_t*)rows__address,
                                    (__global const uint16_t*)w__address, cols, (__global unsigned int*)over__address,
                                    64u, 4u, ws, xs, lev4, lev8);
}
__kernel void khronos_opencl2_base__tile_few(nn__expert_groups g, ulong out__address, ulong acc__address, ulong x__address,
                                        ulong rows__address, ulong w__address, uint64_t cols, ulong over__address) {
    __local float ws[KHRONOS_OPENCL2_BASE__ZZPRIVATE_KT * KHRONOS_OPENCL2_BASE__ZZPRIVATE_WP];
    __local float xs[KHRONOS_OPENCL2_BASE__ZZPRIVATE_KT * KHRONOS_OPENCL2_BASE__ZZPRIVATE_XP];
    __local float lev4[16];
    __local float lev8[256];
    khronos_opencl2_base__zzprivate_tile(g, (__global uint16_t*)out__address, (__global float*)acc__address,
                                    (__global const uint16_t*)x__address, (__global const uint32_t*)rows__address,
                                    (__global const uint16_t*)w__address, cols, (__global unsigned int*)over__address,
                                    16u, 1u, ws, xs, lev4, lev8);
}
#endif /* __OPENCL_C_VERSION__ */

/* ══ ⭐⭐ A PROMPT'S ROWS THROUGH A LATENT'S ATTENTION AND KDA — nn's KERNELS' OUTPUTS TO THE BIT ═══════════════════════
 * The doors a prompt read as rows brings (▶ the ROCm family's `kda.cuh`, `attention.cuh` and `index.cuh`), in OpenCL C.
 * ⭐ EACH OUTPUT IS nn's GENERIC KERNEL's, BIT FOR BIT, ON THE SAME DEVICE: the same products added in the same order as
 *   nn's body, and every sum across a work-group a `work_group_reduce_add` — nn's `lanes_sum` in this family — over the
 *   same lanes holding the same parts (or over fewer, where nn's door gives the rest zeros). What is the family's own is
 *   what a lane keeps between rows, what a work-group stages in local memory and how many outputs a work-group makes:
 *   · KDA's steps — a lane's column of the state in its registers for every row, the row's `q`, `k` and decays staged
 *   · MLA's absorb — `R` rows' queries of a head staged, a weight loaded once for them
 *   · MLA's expand — eight weight rows in the lanes' registers for `R` rows
 *   · the latent's grouped scores — 64 heads by 64 keys a work-group, the width staged a slice at a time
 *   · the mix over rows of their own — `Q` heads' weights staged, a value loaded once for them
 *   · the indexer's pool scores — `G` pools of a row a work-group, a query's element loaded once for them
 * ⛳ TWO SHAPES, AN INTEGRATED GPU'S AND A DISCRETE CARD'S, where a shape is a choice (▶ khronos_opencl1_base's): an
 *   integrated GPU shares the host's memory and its bandwidth, so each load serves twice as many outputs there. `nn.cuh`
 *   chooses.
 * ⛳ NO SUB-GROUPS: work-group functions and local memory are OpenCL C 2.0's own, so these are outside the guard above. */
#if defined(__OPENCL_C_VERSION__)

/* A helper whose constant arguments — `R` rows, `Q` heads, `G` pools — size its arrays, inlined into each kernel so they are
 * registers: left to the compiler, expand's took 135 registers and 12 bytes of scratch a lane against 55 and none
 * (`MEASURED`, ROCm's clang for gfx906, `-Rpass-analysis=kernel-resource-usage`), and the indexer's choice 32 bytes. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED __attribute__((always_inline))

/* ══ ⭐ nn's ORDER OVER A HEAD OF 128 (NN-290's 1a, ⚖ 2026-12-18 "go with P=64"; ▶ nn's `nn__kda__zzprivate_step_head`) ══════
 * nn's reductions: a vector's 4-byte units dealt round-robin to 64 partials, each a fused chain from +0, then the halving
 * tree. Over 128 halves (staged as floats) a unit is two elements — partial `p` is fma(v₂ₚ₊₁², fma(v₂ₚ², +0)); over a
 * column's 128 float terms a unit is one — partial `p` the terms `p` and `p + 64`. Every lane makes each sum itself from
 * what the work-group staged, so every lane has nn's float; each operation said as nn says it (`nn_base__float__*`). */
static inline KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED float khronos_opencl2_base__zzprivate_squares128_1a(__local const float* v) {
    float p[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float a0 = v[2u * i], a1 = v[2u * i + 1u], b0 = v[2u * i + 64u], b1 = v[2u * i + 65u];
        p[i] = nn_base__float__add(nn_base__float__multiply_add(a1, a1, nn_base__float__multiply_add(a0, a0, 0.0f)),
                                   nn_base__float__multiply_add(b1, b1, nn_base__float__multiply_add(b0, b0, 0.0f)));
    }
    for (uint32_t h = 16u; h >= 1u; h /= 2u) {
        for (uint32_t i = 0u; i < h; ++i) p[i] = nn_base__float__add(p[i], p[i + h]);
        if (h == 1u) break;
    }
    return p[0];
}
/* A column's sum over its 128 float terms: `scaled` 0, term `i` fma(col_i, h_i, ·) — Sᵀq; 1, fma(col_i · h_i rounded, s, ·) —
 *   KDA's Sᵀk with `inv_k`. */
static inline KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED float khronos_opencl2_base__zzprivate_column128_1a(const float* col, __local const float* h,
                                                                                                  float scale, uint32_t scaled) {
    float p[32];
#pragma unroll
    for (uint32_t i = 0u; i < 32u; ++i) {
        float pair[2];
#pragma unroll
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t a = i + 32u * s, b = a + 64u;
            pair[s] = scaled != 0u
                ? nn_base__float__multiply_add(nn_base__float__multiply(col[b], h[b]), scale,
                                               nn_base__float__multiply_add(nn_base__float__multiply(col[a], h[a]), scale, 0.0f))
                : nn_base__float__multiply_add(col[b], h[b], nn_base__float__multiply_add(col[a], h[a], 0.0f));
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

/* ⭐ KDA's STEPS OVER A PROMPT'S ROWS AT A HEAD OF 128 — nn's `nn__matrix__attention_kimi_delta_step_decayed`: a work-group a head and a lane a column of
 *   its state, held in the lane's registers for every row of the call and written once at the end. The row's `q`, `k` and
 *   decays, the same for every lane, are staged in local memory, two rows' places taking turns so one barrier a row keeps
 *   a row's reads ahead of the next row's writes; the readout halves the same, a second barrier a row before every lane
 *   sums their squares. Every sum nn's (▶ `squares128_1a`, `column128_1a`). */
__kernel void khronos_opencl2_base__kda_steps(ulong S__address, ulong conved__address, ulong eg__address, ulong b__address,
                                         ulong gate__address, ulong w__address, ulong out__address, uint64_t heads, float eps,
                                         uint64_t rows, ulong over__address) {
    __global float* S = (__global float*)S__address;
    __global const uint16_t* conved = (__global const uint16_t*)conved__address;
    __global const float* eg = (__global const float*)eg__address;
    __global const uint16_t* b = (__global const uint16_t*)b__address;
    __global const uint16_t* gate = (__global const uint16_t*)gate__address;
    __global const uint16_t* w = (__global const uint16_t*)w__address;
    __global uint16_t* out = (__global uint16_t*)out__address;
    __global unsigned int* over = (__global unsigned int*)over__address;
    __local float qs[2][128], ks[2][128], es[2][128], ro[2][128];
    const uint32_t D = 128u, j = (uint32_t)get_local_id(0);
    const uint64_t width = heads * D;
    __global const uint16_t* qa = conved;
    __global const uint16_t* ka = conved + rows * width;
    __global const uint16_t* va = conved + 2ul * rows * width;
    for (uint64_t h = get_group_id(0); h < heads; h += get_num_groups(0)) {
        __global float* Sh = S + h * D * D;
        float col[128];
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) col[i] = Sh[i * D + j];
        for (uint64_t t = 0ul; t < rows; ++t) {
            const uint64_t r = t * width + h * D;
            const uint32_t at = (uint32_t)(t & 1ul);
            const float qi = nn__silicon__half_to_float(qa[r + j]), ki = nn__silicon__half_to_float(ka[r + j]);
            qs[at][j] = qi; ks[at][j] = ki; es[at][j] = eg[r + j];
            barrier(CLK_LOCAL_MEM_FENCE);
            const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[t * heads + h])));
            const float inv_q = 1.0f / nn__silicon__sqrtf(khronos_opencl2_base__zzprivate_squares128_1a(qs[at]) + 1e-6f) / nn__silicon__sqrtf((float)D);
            const float inv_k = 1.0f / nn__silicon__sqrtf(khronos_opencl2_base__zzprivate_squares128_1a(ks[at]) + 1e-6f);
#pragma unroll
            for (uint32_t i = 0u; i < D; ++i) col[i] = nn_base__float__multiply(col[i], es[at][i]);
            const float kv = khronos_opencl2_base__zzprivate_column128_1a(col, ks[at], inv_k, 1u);
            const float delta = nn_base__float__multiply(nn_base__float__add(nn__silicon__half_to_float(va[r + j]), -kv), beta);
#pragma unroll
            for (uint32_t i = 0u; i < D; ++i) col[i] = nn_base__float__multiply_add(nn_base__float__multiply(ks[at][i], inv_k), delta, col[i]);
            const float o = khronos_opencl2_base__zzprivate_column128_1a(col, qs[at], 0.0f, 0u);
            const float oj = nn__silicon__half_to_float(nn_base__half__from_float(o * inv_q, over));   /* rounded, as nn's readout is */
            ro[at][j] = oj;
            barrier(CLK_LOCAL_MEM_FENCE);
            const float scale = 1.0f / nn__silicon__sqrtf(khronos_opencl2_base__zzprivate_squares128_1a(ro[at]) / (float)D + eps);
            const float gz = nn__silicon__half_to_float(gate[r + j]);
            out[r + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(w[j]) / (1.0f + nn__silicon__expf(-gz)), over);
        }
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) Sh[i * D + j] = col[i];
    }
}

/* ⭐ MLA's ABSORB — nn's `absorb` and `absorb_rows` in nn's order (NN-290's 1a): a work-group a head's `lanes` latent columns
 *   over `R` rows, a lane a column, its sum over the query's `nope` halves — units of two dealt to 64 partials, each a fused
 *   chain from +0, then the halving tree — the partials made in bit-reversed order, so the tree is a left-to-right pairwise
 *   sum a row builds on a stack of seven as they come (▶ `absorb_push`); the `R` rows' queries of the head staged in local
 *   memory, so every weight loaded serves `R` rows. */
static inline KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED void khronos_opencl2_base__zzprivate_absorb_push(float* stack, uint32_t n, float v) {
    uint32_t depth = popcount(n);
    for (uint32_t m = n + 1u; (m & 1u) == 0u; m >>= 1) v = nn_base__float__add(stack[--depth], v);
    stack[depth] = v;
}
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_ABSORB_STAGE 4096u    /* the query elements a work-group stages: `R` rows of `nope` */
static inline KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED void khronos_opencl2_base__zzprivate_absorb(__global uint16_t* out,
                                                                                        __global const uint16_t* query,
                                                                                        __global const uint16_t* weights, uint64_t heads,
                                                                                        uint64_t nope, uint64_t latent,
                                                                                        uint64_t stride, float scale, uint64_t rows,
                                                                                        __global unsigned int* overflowed,
                                                                                        const uint32_t R, __local float* qs) {
    const uint32_t lane = (uint32_t)get_local_id(0), n = (uint32_t)get_local_size(0);
    const uint64_t cgroups = (latent + n - 1u) / n, hc_all = heads * cgroups, items = hc_all * ((rows + R - 1u) / R);
    for (uint64_t x = get_group_id(0); x < items; x += get_num_groups(0)) {
        const uint64_t hc = x % hc_all, t0 = (x / hc_all) * R, h = hc / cgroups, c = (hc % cgroups) * n + lane;
        barrier(CLK_LOCAL_MEM_FENCE);                                  /* the item before has read its stage */
        for (uint64_t e = lane; e < (uint64_t)R * nope; e += n) {
            const uint64_t r = e / nope, i = e - r * nope;
            qs[e] = t0 + r < rows ? nn__silicon__half_to_float(query[(t0 + r) * heads * nope + h * nope + i]) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (c >= latent) continue;
        __global const uint16_t* wc = weights + h * stride * latent + c;
        const uint64_t units = nope / 2u;
        float stack[16][7];
#pragma unroll
        for (uint32_t n6 = 0u; n6 < 64u; ++n6) {
            const uint32_t p = ((n6 & 1u) << 5) | ((n6 & 2u) << 3) | ((n6 & 4u) << 1) | ((n6 & 8u) >> 1) | ((n6 & 16u) >> 3) | ((n6 & 32u) >> 5);
            float part[16];
            for (uint32_t r = 0u; r < R; ++r) part[r] = 0.0f;
            for (uint64_t u = p; u < units; u += 64u) {
                const float w0 = nn__silicon__half_to_float(wc[(2u * u) * latent]), w1 = nn__silicon__half_to_float(wc[(2u * u + 1u) * latent]);
                for (uint32_t r = 0u; r < R; ++r)
                    part[r] = nn_base__float__multiply_add(w1, qs[r * nope + 2u * u + 1u], nn_base__float__multiply_add(w0, qs[r * nope + 2u * u], part[r]));
            }
            for (uint32_t r = 0u; r < R; ++r) khronos_opencl2_base__zzprivate_absorb_push(stack[r], n6, part[r]);
        }
        for (uint32_t r = 0u; r < R; ++r)
            if (t0 + r < rows) out[(t0 + r) * heads * latent + h * latent + c] = nn_base__half__from_float(stack[r][0] * scale, overflowed);
    }
}
__kernel void khronos_opencl2_base__absorb1(ulong out__address, ulong q__address, ulong W__address, uint64_t heads, uint64_t nope,
                                       uint64_t latent, uint64_t stride, float scale, uint64_t rows, ulong over__address) {
    __local float qs[KHRONOS_OPENCL2_BASE__ZZPRIVATE_ABSORB_STAGE];
    khronos_opencl2_base__zzprivate_absorb((__global uint16_t*)out__address, (__global const uint16_t*)q__address,
                                      (__global const uint16_t*)W__address, heads, nope, latent, stride, scale, rows,
                                      (__global unsigned int*)over__address, 1u, qs);
}
__kernel void khronos_opencl2_base__absorb8(ulong out__address, ulong q__address, ulong W__address, uint64_t heads, uint64_t nope,
                                       uint64_t latent, uint64_t stride, float scale, uint64_t rows, ulong over__address) {
    __local float qs[KHRONOS_OPENCL2_BASE__ZZPRIVATE_ABSORB_STAGE];
    khronos_opencl2_base__zzprivate_absorb((__global uint16_t*)out__address, (__global const uint16_t*)q__address,
                                      (__global const uint16_t*)W__address, heads, nope, latent, stride, scale, rows,
                                      (__global unsigned int*)over__address, 8u, qs);
}
__kernel void khronos_opencl2_base__absorb16(ulong out__address, ulong q__address, ulong W__address, uint64_t heads, uint64_t nope,
                                       uint64_t latent, uint64_t stride, float scale, uint64_t rows, ulong over__address) {
    __local float qs[KHRONOS_OPENCL2_BASE__ZZPRIVATE_ABSORB_STAGE];
    khronos_opencl2_base__zzprivate_absorb((__global uint16_t*)out__address, (__global const uint16_t*)q__address,
                                      (__global const uint16_t*)W__address, heads, nope, latent, stride, scale, rows,
                                      (__global unsigned int*)over__address, 16u, qs);
}

/* ⭐ MLA's EXPAND OVER A LATENT OF AT MOST 512 — nn's `expand` and `expand_rows` in nn's order (NN-290's 1a): a work-group of 256
 *   eight of a head's outputs over `R` rows — four quarters of 64 lanes, a quarter two outputs, lane `l` of a quarter partial `l`
 *   of each, its units `l`, `l + 64`, … a fused chain from +0 — then each output's 64 partials through local memory and its
 *   halving tree by one lane. The eight weight rows loaded once for the `R` rows. */
static inline KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED void khronos_opencl2_base__zzprivate_expand(__global uint16_t* out,
                                                                                        __global const uint16_t* o,
                                                                                        __global const uint16_t* weights, uint64_t heads,
                                                                                        uint64_t width, uint64_t latent,
                                                                                        uint64_t stride, uint64_t offset,
                                                                                        uint64_t rows, __global unsigned int* overflowed,
                                                                                        const uint32_t R, __local float* parts) {
    const uint32_t J = 8u, L = (uint32_t)get_local_id(0);
    const uint32_t q4 = L / 64u, l = L % 64u;                          /* the lane's quarter (its outputs 2q4, 2q4 + 1) and its partial */
    const uint64_t units = latent / 2u;
    const uint64_t per = width / J, outs = heads * per, items = outs * ((rows + R - 1u) / R);
    for (uint64_t x = get_group_id(0); x < items; x += get_num_groups(0)) {
        const uint64_t hj = x % outs, t0 = (x / outs) * R, h = hj / per, j0 = (hj % per) * J;
        const uint64_t tn = rows - t0 < R ? rows - t0 : R;
        float wv[2][8];
#pragma unroll
        for (uint32_t jj = 0u; jj < 2u; ++jj) {
            __global const uint16_t* row = weights + (h * stride + offset + j0 + 2u * q4 + jj) * latent;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint64_t u = l + 64u * k;
                wv[jj][2u * k] = u < units ? nn__silicon__half_to_float(row[2u * u]) : 0.0f;
                wv[jj][2u * k + 1u] = u < units ? nn__silicon__half_to_float(row[2u * u + 1u]) : 0.0f;
            }
        }
        for (uint64_t r = 0u; r < tn; ++r) {
            __global const uint16_t* xr = o + (t0 + r) * heads * latent + h * latent;
            float xv[8];
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint64_t u = l + 64u * k;
                xv[2u * k] = u < units ? nn__silicon__half_to_float(xr[2u * u]) : 0.0f;
                xv[2u * k + 1u] = u < units ? nn__silicon__half_to_float(xr[2u * u + 1u]) : 0.0f;
            }
#pragma unroll
            for (uint32_t jj = 0u; jj < 2u; ++jj) {
                float part = 0.0f;
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    if (l + 64u * k >= units) break;
                    part = nn_base__float__multiply_add(wv[jj][2u * k], xv[2u * k], part);
                    part = nn_base__float__multiply_add(wv[jj][2u * k + 1u], xv[2u * k + 1u], part);
                }
                parts[(2u * q4 + jj) * 64u + l] = part;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (L < J) {
                float t[64];
                for (uint32_t i = 0u; i < 64u; ++i) t[i] = parts[L * 64u + i];
                for (uint32_t hh = 32u; hh >= 1u; hh /= 2u) {
                    for (uint32_t i = 0u; i < hh; ++i) t[i] = nn_base__float__add(t[i], t[i + hh]);
                    if (hh == 1u) break;
                }
                out[(t0 + r) * heads * width + h * width + j0 + L] = nn_base__half__from_float(t[0], overflowed);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}
__kernel void khronos_opencl2_base__expand16(ulong out__address, ulong o__address, ulong W__address, uint64_t heads, uint64_t width,
                                        uint64_t latent, uint64_t stride, uint64_t offset, uint64_t rows, ulong over__address) {
    __local float parts[8u * 64u];
    khronos_opencl2_base__zzprivate_expand((__global uint16_t*)out__address, (__global const uint16_t*)o__address,
                                      (__global const uint16_t*)W__address, heads, width, latent, stride, offset, rows,
                                      (__global unsigned int*)over__address, 16u, parts);
}
__kernel void khronos_opencl2_base__expand32(ulong out__address, ulong o__address, ulong W__address, uint64_t heads, uint64_t width,
                                        uint64_t latent, uint64_t stride, uint64_t offset, uint64_t rows, ulong over__address) {
    __local float parts[8u * 64u];
    khronos_opencl2_base__zzprivate_expand((__global uint16_t*)out__address, (__global const uint16_t*)o__address,
                                      (__global const uint16_t*)W__address, heads, width, latent, stride, offset, rows,
                                      (__global unsigned int*)over__address, 32u, parts);
}

/* ⭐ THE GROUPED SCORES IN TILES — nn's `scores_grouped` and `scores_grouped_rows` where a kv head's queries are many: its work
 *   is the GEMM it is, its rows the group's query heads, its columns the key positions, summed over the head's width — 64
 *   heads by 64 positions a work-group of 256, the width 64 columns at a time staged in local memory, a lane 4 heads by 4
 *   positions 16 apart. Each dot is nn's: one chain of `dot2` over the width's pairs in order, then the scale; the keys are
 *   read once for every head of the group, where nn's lanes read them eight positions at a time. Row `u` of the rows form
 *   is the one-row form at its own length. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_LT_KT 64u      /* the width a slice stages; its pairs a row of 32, one over for the banks */
static inline KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED void khronos_opencl2_base__zzprivate_scores_tile(__global float* p,
                                                                                             __global const uint16_t* q,
                                                                                             __global const uint16_t* k,
                                                                                             uint64_t q_heads, uint64_t kv_heads,
                                                                                             uint64_t head_dim, uint64_t length,
                                                                                             uint64_t g, uint64_t mi, uint64_t ni,
                                                                                             __local uint (*qs)[33],
                                                                                             __local uint (*ks)[33]) {
    const uint32_t t = (uint32_t)get_local_id(0), n = (uint32_t)get_local_size(0);
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = q_heads / kv_heads, krow = kv_heads * head_dim, m0 = mi * 64u, n0 = ni * 64u;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dim);
    float sum[4][4];
#pragma unroll
    for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) sum[a][c] = 0.0f;
    for (uint64_t k0 = 0u; k0 < head_dim; k0 += KHRONOS_OPENCL2_BASE__ZZPRIVATE_LT_KT) {
        /* a slice: 64 query heads and 64 keys, eight halves an item, two items a lane */
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t i = t + n * s, r = i / 8u, c = (i % 8u) * 4u;
            uint4 qv = (uint4)(0u), kv = (uint4)(0u);
            const uint64_t m = m0 + r, pos = n0 + r;
            if (m < group) qv = vload4(0, (__global const uint*)(q + (g * group + m) * head_dim + k0 + 2u * c));
            if (pos < length) kv = vload4(0, (__global const uint*)(k + pos * krow + g * head_dim + k0 + 2u * c));
            qs[r][c] = qv.x; qs[r][c + 1u] = qv.y; qs[r][c + 2u] = qv.z; qs[r][c + 3u] = qv.w;
            ks[r][c] = kv.x; ks[r][c + 1u] = kv.y; ks[r][c + 2u] = kv.z; ks[r][c + 3u] = kv.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll 4
        for (uint32_t c = 0u; c < KHRONOS_OPENCL2_BASE__ZZPRIVATE_LT_KT / 2u; ++c) {
            uint qv[4], kv[4];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a) qv[a] = qs[tr + a][c];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) kv[j] = ks[tp + 16u * j][c];
#pragma unroll
            for (uint32_t a = 0u; a < 4u; ++a)
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) sum[a][j] = nn__silicon__dot2(qv[a], kv[j], sum[a][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
#pragma unroll
    for (uint32_t a = 0u; a < 4u; ++a) {
        const uint64_t m = m0 + tr + a;
        if (m >= group) continue;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint64_t pos = n0 + tp + 16u * j;
            if (pos < length) p[(g * group + m) * length + pos] = sum[a][j] * scale;
        }
    }
}
__kernel void khronos_opencl2_base__latent_scores(ulong p__address, ulong q__address, ulong k__address, uint64_t q_heads, uint64_t kv_heads,
                                             uint64_t head_dim, uint64_t length) {
    __local uint qs[64][33];
    __local uint ks[64][33];
    __global float* p = (__global float*)p__address;
    __global const uint16_t* q = (__global const uint16_t*)q__address;
    __global const uint16_t* k = (__global const uint16_t*)k__address;
    const uint64_t mt = (q_heads / kv_heads + 63u) / 64u, nt = (length + 63u) / 64u;
    for (uint64_t b = get_group_id(0); b < kv_heads * mt * nt; b += get_num_groups(0))
        khronos_opencl2_base__zzprivate_scores_tile(p, q, k, q_heads, kv_heads, head_dim, length, b / (mt * nt), (b / nt) % mt, b % nt, qs, ks);
}
__kernel void khronos_opencl2_base__latent_scores_rows(ulong p__address, uint64_t p_row, ulong q__address, uint64_t q_row, ulong k__address,
                                                  uint64_t k_row, ulong lens__address, uint64_t q_heads, uint64_t kv_heads,
                                                  uint64_t head_dim, uint64_t most, uint64_t rows) {
    __local uint qs[64][33];
    __local uint ks[64][33];
    __global float* p = (__global float*)p__address;
    __global const uint16_t* q = (__global const uint16_t*)q__address;
    __global const uint16_t* k = (__global const uint16_t*)k__address;
    __global const uint32_t* lens = (__global const uint32_t*)lens__address;
    const uint64_t mt = (q_heads / kv_heads + 63u) / 64u, nt = (most + 63u) / 64u, per = kv_heads * mt * nt;
    for (uint64_t b = get_group_id(0); b < rows * per; b += get_num_groups(0)) {
        const uint64_t u = b / per, rest = b - u * per, length = (uint64_t)lens[u];
        const uint64_t ni = rest % nt;
        if (ni * 64u >= length) continue;                                    /* the work-group's alike: the row's keys end before it */
        khronos_opencl2_base__zzprivate_scores_tile(p + u * p_row, q + u * q_row, k + u * k_row, q_heads, kv_heads, head_dim, length,
                                               rest / (mt * nt), (rest / nt) % mt, ni, qs, ks);
    }
}

/* ⭐ THE MIX FOR `rows` QUERIES, EACH OVER VALUES OF ITS OWN — nn's `mix_rows`: a work-group `Q` of a row's query heads of one
 *   kv head by `lanes` of the head's columns, a lane a column, each sum over the row's positions in order as nn's lane adds
 *   it; a value loaded once for the `Q` heads, and their weights staged in local memory `T` positions at a time. */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_MIX_T 64u
static inline KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED void khronos_opencl2_base__zzprivate_mix_rows(__global uint16_t* out, uint64_t o_row,
                                                                                          __global const float* scores, uint64_t p_row,
                                                                                          __global const uint16_t* vector,
                                                                                          uint64_t v_row,
                                                                                          __global const uint32_t* lens,
                                                                                          uint64_t query_heads, uint64_t key_value_heads,
                                                                                          uint64_t head_dimension, uint64_t rows,
                                                                                          __global unsigned int* overflowed,
                                                                                          const uint32_t Q, __local float* ps) {
    const uint32_t T = KHRONOS_OPENCL2_BASE__ZZPRIVATE_MIX_T, lane = (uint32_t)get_local_id(0), n = (uint32_t)get_local_size(0);
    const uint64_t group = query_heads / key_value_heads, row = key_value_heads * head_dimension;
    const uint64_t q_tiles = (group + Q - 1u) / Q, e_tiles = (head_dimension + n - 1u) / n, per = key_value_heads * q_tiles * e_tiles;
    for (uint64_t b = get_group_id(0); b < rows * per; b += get_num_groups(0)) {
        const uint64_t u = b / per, rest = b - u * per, et = rest % e_tiles, qt = (rest / e_tiles) % q_tiles, g = rest / (e_tiles * q_tiles);
        const uint64_t length = (uint64_t)lens[u], e = et * n + lane, h0 = g * group + qt * Q;
        const uint64_t qn = group - qt * Q < Q ? group - qt * Q : Q;
        __global const float* pu = scores + u * p_row;
        __global const uint16_t* vg = vector + u * v_row + g * head_dimension + e;
        float sum[16];
#pragma unroll
        for (uint32_t a = 0u; a < Q; ++a) sum[a] = 0.0f;
        for (uint64_t t0 = 0u; t0 < length; t0 += T) {
            const uint64_t span = length - t0 < T ? length - t0 : T;
            barrier(CLK_LOCAL_MEM_FENCE);                              /* the positions before have been read */
            for (uint32_t s = lane; s < Q * T; s += n) {
                const uint32_t a = s / T, i = s % T;
                ps[s] = a < qn && i < span ? pu[(h0 + a) * length + t0 + i] : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (e < head_dimension)
                for (uint32_t i = 0u; i < (uint32_t)span; ++i) {
                    const float vf = nn__silicon__half_to_float(vg[(t0 + i) * row]);
#pragma unroll
                    for (uint32_t a = 0u; a < Q; ++a) sum[a] += ps[a * T + i] * vf;
                }
        }
        if (e < head_dimension)
            for (uint32_t a = 0u; a < (uint32_t)qn; ++a) out[u * o_row + (h0 + a) * head_dimension + e] = nn_base__half__from_float(sum[a], overflowed);
    }
}
__kernel void khronos_opencl2_base__mix_rows8(ulong o__address, uint64_t o_row, ulong p__address, uint64_t p_row, ulong v__address,
                                         uint64_t v_row, ulong lens__address, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                         uint64_t rows, ulong over__address) {
    __local float ps[8 * KHRONOS_OPENCL2_BASE__ZZPRIVATE_MIX_T];
    khronos_opencl2_base__zzprivate_mix_rows((__global uint16_t*)o__address, o_row, (__global const float*)p__address, p_row,
                                        (__global const uint16_t*)v__address, v_row, (__global const uint32_t*)lens__address,
                                        q_heads, kv_heads, head_dim, rows, (__global unsigned int*)over__address, 8u, ps);
}
__kernel void khronos_opencl2_base__mix_rows16(ulong o__address, uint64_t o_row, ulong p__address, uint64_t p_row, ulong v__address,
                                         uint64_t v_row, ulong lens__address, uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim,
                                         uint64_t rows, ulong over__address) {
    __local float ps[16 * KHRONOS_OPENCL2_BASE__ZZPRIVATE_MIX_T];
    khronos_opencl2_base__zzprivate_mix_rows((__global uint16_t*)o__address, o_row, (__global const float*)p__address, p_row,
                                        (__global const uint16_t*)v__address, v_row, (__global const uint32_t*)lens__address,
                                        q_heads, kv_heads, head_dim, rows, (__global unsigned int*)over__address, 16u, ps);
}

/* ⭐ THE INDEXER's POOL SCORES — nn's `nn__vector__attention_index_scores` and `nn__matrix__attention_index_scores`: a work-group of 64 lanes `G` pools of a row, lane
 *   `h` a head's chain of products over each as nn's lane makes it, a query's element loaded once for the `G`, and each
 *   pool's 64 parts folded as nn folds them. Row `u` is position `len0 + u − 1`, scoring its `(len0 + u) / kpool` finished
 *   pools; the one-row door is one row at `kpool` 1. */
static inline KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED void khronos_opencl2_base__zzprivate_index_scores(__global float* scores,
                                                                                              uint64_t scores_row,
                                                                                              __global const uint16_t* query,
                                                                                              __global const uint16_t* weight,
                                                                                              __global const uint16_t* pooled,
                                                                                              uint64_t heads, uint64_t dim,
                                                                                              uint64_t len0, uint64_t kpool,
                                                                                              uint64_t rows, float scale,
                                                                                              const uint32_t G) {
    const uint64_t h = get_local_id(0), most = (len0 + rows - 1u) / kpool, groups = (most + G - 1u) / G;
    const float per_head = 1.0f / nn__silicon__sqrtf((float)heads);
    for (uint64_t x = get_group_id(0); x < rows * groups; x += get_num_groups(0)) {
        const uint64_t u = x / groups, base = (x - u * groups) * G, pools = (len0 + u) / kpool;
        if (base >= pools) continue;                                     /* the same for every lane of the work-group */
        const uint64_t here = pools - base < G ? pools - base : G;
        float dot[16];
#pragma unroll
        for (uint32_t i = 0u; i < G; ++i) dot[i] = 0.0f;
        if (h < heads) {
            __global const uint16_t* qh = query + u * heads * dim + h * dim;
            __global const uint16_t* pb = pooled + base * dim;
            for (uint64_t c = 0u; c < dim; ++c) {
                const float qf = nn__silicon__half_to_float(qh[c]);
#pragma unroll
                for (uint32_t i = 0u; i < G; ++i)
                    if (i < here) dot[i] += qf * nn__silicon__half_to_float(pb[i * dim + c]);
            }
        }
        const float wh = h < heads ? nn__silicon__half_to_float(weight[u * heads + h]) : 0.0f;
        float parts[16];
#pragma unroll
        for (uint32_t i = 0u; i < G; ++i) {
            float part = 0.0f;
            if (h < heads && i < here) {
                const float d = dot[i] * scale;
                part += (d > 0.0f ? d : 0.0f) * wh * per_head;
            }
            parts[i] = part;
        }
        nn__silicon__lanes_sums(parts, G);
        if (h == 0u)
            for (uint32_t i = 0u; i < (uint32_t)here; ++i) scores[u * scores_row + base + i] = parts[i];
    }
}
__kernel void khronos_opencl2_base__index_scores8(ulong scores__address, uint64_t scores_row, ulong q__address, ulong w__address,
                                             ulong pooled__address, uint64_t heads, uint64_t dim, uint64_t len0, uint64_t kpool,
                                             uint64_t rows, float scale) {
    khronos_opencl2_base__zzprivate_index_scores((__global float*)scores__address, scores_row, (__global const uint16_t*)q__address,
                                            (__global const uint16_t*)w__address, (__global const uint16_t*)pooled__address,
                                            heads, dim, len0, kpool, rows, scale, 8u);
}
__kernel void khronos_opencl2_base__index_scores16(ulong scores__address, uint64_t scores_row, ulong q__address, ulong w__address,
                                             ulong pooled__address, uint64_t heads, uint64_t dim, uint64_t len0, uint64_t kpool,
                                             uint64_t rows, float scale) {
    khronos_opencl2_base__zzprivate_index_scores((__global float*)scores__address, scores_row, (__global const uint16_t*)q__address,
                                            (__global const uint16_t*)w__address, (__global const uint16_t*)pooled__address,
                                            heads, dim, len0, kpool, rows, scale, 16u);
}

/* ⭐ THE INDEXER's CHOICE — nn's `nn__vector__attention_index_select` and `nn__matrix__attention_index_select`: the same pools chosen, their positions written in the
 *   same order. The `k`-th largest key is found by four passes of a 256-bin count in local memory, eight bits a pass from
 *   the top — nn's body counts across the work-group a bit at a time, 32 sums — and the pools above it, then its ties by
 *   lowest index, are chosen by every lane over its own run of pools and placed by scans, where nn's first lane walks the
 *   pools twice alone. Every sum here is of whole numbers, so any order of adding is nn's, and the choice is nn's to the
 *   bit. A work-group of 256, a lane a bin. */
static inline uint32_t khronos_opencl2_base__zzprivate_key(float f) {
    const uint32_t u = as_uint(f);
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}
static inline KHRONOS_OPENCL2_BASE__ZZPRIVATE_INLINED void khronos_opencl2_base__zzprivate_select(__global uint32_t* index,
                                                                                        __global uint32_t* count,
                                                                                        __global const float* scores,
                                                                                        uint64_t pools, uint64_t k, uint64_t kpool,
                                                                                        uint64_t tail_first, uint64_t tail,
                                                                                        __local uint* bins) {
    const uint32_t lane = (uint32_t)get_local_id(0), n = (uint32_t)get_local_size(0);
    const bool all = pools <= k;
    uint32_t cut = 0u;
    if (!all) {
        uint32_t mask = 0u, need = (uint32_t)k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            barrier(CLK_LOCAL_MEM_FENCE);                              /* the pass before has read its bins */
            bins[lane] = 0u;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint64_t p = lane; p < pools; p += n) {
                const uint32_t key = khronos_opencl2_base__zzprivate_key(scores[p]);
                if ((key & mask) == cut) atomic_inc(&bins[(key >> (uint32_t)shift) & 255u]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            /* lane `L` the bin of digit 255 − L: its scan the keys at that digit or above, and the digit of the `need`-th largest
             * the first lane whose scan reaches `need` */
            const uint32_t here = bins[255u - lane], at_or_above = work_group_scan_inclusive_add(here);
            const uint32_t first = work_group_reduce_min(at_or_above >= need ? lane : n);
            const uint32_t above = work_group_broadcast(at_or_above - here, (size_t)first);
            cut |= (255u - first) << (uint32_t)shift;
            mask |= 255u << (uint32_t)shift;
            need -= above;
        }
    }
    /* a lane's own run of pools, in order */
    const uint64_t per = (pools + n - 1u) / n, p0 = (uint64_t)lane * per < pools ? (uint64_t)lane * per : pools;
    const uint64_t p1 = p0 + per < pools ? p0 + per : pools;
    uint32_t above_here = 0u, ties_here = 0u;
    if (!all)
        for (uint64_t p = p0; p < p1; ++p) {
            const uint32_t key = khronos_opencl2_base__zzprivate_key(scores[p]);
            above_here += key > cut ? 1u : 0u;
            ties_here += key == cut ? 1u : 0u;
        }
    const uint32_t ties = all ? 0u : (uint32_t)k - work_group_reduce_add(above_here);
    const uint32_t ties_before = work_group_scan_exclusive_add(ties_here);
    const uint32_t ties_mine = ties_before >= ties ? 0u : (ties - ties_before < ties_here ? ties - ties_before : ties_here);
    const uint32_t taken_here = all ? (uint32_t)(p1 - p0) : above_here + ties_mine;
    const uint32_t before = work_group_scan_exclusive_add(taken_here), taken = work_group_reduce_add(taken_here);
    uint64_t at = (uint64_t)before * kpool;
    uint32_t ties_left = ties_mine;
    for (uint64_t p = p0; p < p1; ++p) {
        bool take = all;
        if (!take) {
            const uint32_t key = khronos_opencl2_base__zzprivate_key(scores[p]);
            if (key > cut) take = true;
            else if (key == cut && ties_left != 0u) { take = true; --ties_left; }
        }
        if (take)
            for (uint64_t i = 0u; i < kpool; ++i) index[at++] = (uint32_t)(p * kpool + i);
    }
    for (uint64_t i = lane; i < tail; i += n) index[(uint64_t)taken * kpool + i] = (uint32_t)(tail_first + i);
    if (lane == 0u) count[0] = (uint32_t)((uint64_t)taken * kpool + tail);
}
__kernel void khronos_opencl2_base__index_select(ulong index__address, ulong count__address, ulong scores__address, uint64_t pools, uint64_t k,
                                            uint64_t kpool, uint64_t tail_first, uint64_t tail) {
    __local uint bins[256];
    if (get_group_id(0) != 0u) return;
    khronos_opencl2_base__zzprivate_select((__global uint32_t*)index__address, (__global uint32_t*)count__address,
                                      (__global const float*)scores__address, pools, k, kpool, tail_first, tail, bins);
}
__kernel void khronos_opencl2_base__index_select_rows(ulong index__address, uint64_t index_row, ulong counts__address, ulong scores__address,
                                                 uint64_t scores_row, uint64_t k, uint64_t kpool, uint64_t len0, uint64_t rows,
                                                 uint64_t tail) {
    __local uint bins[256];
    __global uint32_t* index = (__global uint32_t*)index__address;
    __global uint32_t* counts = (__global uint32_t*)counts__address;
    __global const float* scores = (__global const float*)scores__address;
    for (uint64_t u = get_group_id(0); u < rows; u += get_num_groups(0)) {
        const uint64_t len = len0 + u, pools = len / kpool;
        khronos_opencl2_base__zzprivate_select(index + u * index_row, counts + u, scores + u * scores_row, pools, k, kpool, pools * kpool,
                                          len - pools * kpool + tail, bins);
    }
}

#endif /* __OPENCL_C_VERSION__ */

/* ══ ⭐⭐ A TOKEN'S SMALL DOORS — GLM's AND DeepSeek's: THE STEP, THE SITES' MAPS, THE ROUTER ══════════════════════════
 * The doors a decoded token meets between its GEMVs (▶ khronos_opencl1_base's, which these are, in OpenCL C 2.0; the ROCm
 * family's `kda.cuh`, `hyper.cuh` and `vector.cuh`). On the MI50 through nn's generic bodies they were 36 to 126 us each
 * alone (`MEASURED`, test/src_gemv_27b_bench.cpp, BENCH_ATTENTION_ONLY / ROWS_ONLY / DEEPSEEK_ONLY).
 * ⭐ EACH OUTPUT IS nn's GENERIC KERNEL's, BIT FOR BIT, ON THE SAME DEVICE: the same products added in the same order as
 *   nn's body, every sum across a work-group a `work_group_reduce_add` (or `_max`) — nn's `lanes_sum` in this family — over
 *   nn's door's lanes, or over fewer where nn's door gives the rest zeros. What is the family's own:
 *   · KDA's step a row — a lane's column of the state in its registers between the step's two passes
 *   · a site's map's logits — a lane's sixteen reads in flight together
 *   · a site's `pre` at four streams — the mix's Sinkhorn iterations sixteen lanes an entry each
 *   · the scored router — each score made once and kept, where nn's body makes every score again each round
 * ⛳ THREE STAY nn's, no faster here as the other families write them (`MEASURED` on the MI50, back to back): the norm of
 *   a row of halves, a lane's sixteen reads in flight (a row of 5,120 22.9 -> 25.0 us, every width slower), and of floats
 *   (within the noise of nn's door), and `nn__vector__sum`, eight halves a lane (5.6 -> 6.9 us), its parts this device's own.
 * ⛳ NO SUB-GROUPS, so these are outside the guard above: an Intel card or iGPU without `cl_khr_subgroups` gets them too.
 *   nn's macros are gone from the text this joins (it is preprocessed before), so the few these need are written here. */
#if defined(__OPENCL_C_VERSION__)
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_RUN            16u   /* a lane's reads in flight */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_MULT           4u    /* the streams of a site's `pre` here */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_SCORE_SIGMOID  1ul   /* nn's `NN__VECTOR__SCORE_SIGMOID` */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_SCORE_SOFTPLUS 2ul   /* nn's `NN__VECTOR__SCORE_SQRT_SOFTPLUS` */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROUTER_MOST    16u   /* nn's `NN__VECTOR__ROUTER_K_MAX`, which the door holds `k` to */

/* ⭐ KDA's STEP A ROW AT A HEAD OF 128 — nn's `nn__vector__attention_kimi_delta_step`: a work-group a head and a lane a column, its column of the state
 *   read once into registers and written once, where nn's body reads and writes it in memory in both passes. Each row's
 *   decay is nn's expression, made by every lane as nn's lane makes it. */
__kernel void khronos_opencl2_base__kda_step(ulong S__address, ulong conved__address, ulong f__address, ulong b__address, ulong dt__address,
                                        ulong a_log__address, ulong gate__address, ulong w__address, ulong out__address, uint64_t heads,
                                        float lower, float eps, ulong over__address) {
    __global float* S = (__global float*)S__address;
    __global const uint16_t* conved = (__global const uint16_t*)conved__address;
    __global const uint16_t* f = (__global const uint16_t*)f__address;
    __global const uint16_t* b = (__global const uint16_t*)b__address;
    __global const uint16_t* dt = (__global const uint16_t*)dt__address;
    __global const uint16_t* a_log = (__global const uint16_t*)a_log__address;
    __global const uint16_t* gate = (__global const uint16_t*)gate__address;
    __global const uint16_t* w = (__global const uint16_t*)w__address;
    __global uint16_t* out = (__global uint16_t*)out__address;
    __global unsigned int* over = (__global unsigned int*)over__address;
    const uint32_t D = 128u, j = (uint32_t)get_local_id(0);
    const uint64_t width = heads * D;
    __local float qs[2][128], ks[2][128], ro[2][128];
    uint32_t at = 0u;
    for (uint64_t h = get_group_id(0); h < heads; h += get_num_groups(0), at ^= 1u) {
        __global float* Sh = S + h * D * D;
        __global const uint16_t* q = conved + h * D;
        __global const uint16_t* k = conved + width + h * D;
        __global const uint16_t* v = conved + 2ul * width + h * D;
        __global const uint16_t* fh = f + h * D;
        __global const uint16_t* dth = dt + h * D;
        const float a = nn__silicon__expf(nn__silicon__half_to_float(a_log[h]));
        const float beta = 1.0f / (1.0f + nn__silicon__expf(-nn__silicon__half_to_float(b[h])));
        qs[at][j] = nn__silicon__half_to_float(q[j]); ks[at][j] = nn__silicon__half_to_float(k[j]);
        barrier(CLK_LOCAL_MEM_FENCE);
        const float inv_q = 1.0f / nn__silicon__sqrtf(khronos_opencl2_base__zzprivate_squares128_1a(qs[at]) + 1e-6f) / nn__silicon__sqrtf((float)D);
        const float inv_k = 1.0f / nn__silicon__sqrtf(khronos_opencl2_base__zzprivate_squares128_1a(ks[at]) + 1e-6f);
        float col[128];
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) col[i] = Sh[i * D + j];
        for (uint32_t i = 0u; i < D; ++i) {
            const float gi = lower / (1.0f + nn__silicon__expf(-a * (nn__silicon__half_to_float(fh[i]) + nn__silicon__half_to_float(dth[i]))));
            col[i] = nn_base__float__multiply(col[i], nn__silicon__expf(gi));
        }
        const float kv = khronos_opencl2_base__zzprivate_column128_1a(col, ks[at], inv_k, 1u);
        const float delta = nn_base__float__multiply(nn_base__float__add(nn__silicon__half_to_float(v[j]), -kv), beta);
#pragma unroll
        for (uint32_t i = 0u; i < D; ++i) {
            col[i] = nn_base__float__multiply_add(nn_base__float__multiply(ks[at][i], inv_k), delta, col[i]);
            Sh[i * D + j] = col[i];
        }
        const float o = khronos_opencl2_base__zzprivate_column128_1a(col, qs[at], 0.0f, 0u);
        const float oj = nn__silicon__half_to_float(nn_base__half__from_float(o * inv_q, over));   /* rounded, as nn's readout is */
        ro[at][j] = oj;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float scale = 1.0f / nn__silicon__sqrtf(khronos_opencl2_base__zzprivate_squares128_1a(ro[at]) / (float)D + eps);
        const float gz = nn__silicon__half_to_float(gate[h * D + j]);
        out[h * D + j] = nn_base__half__from_float(oj * scale * nn__silicon__half_to_float(w[j]) / (1.0f + nn__silicon__expf(-gz)), over);
    }
}

/* ⭐ A SITE'S MAP'S LOGITS — nn's `nn__vector__attention_hyper_connection_logits` and `nn__vector__attention_hyper_connection_logits_fp32`: a work-group a logit and a lane a stride of the
 *   streams, a lane's squares and products element by element, then the work-group's fold — nn's sums in nn's order; a
 *   lane's elements read sixteen at a time, all in flight together, where nn's body waits for each before the next.
 *   `half_streams` says which the streams are: GLM's halves or DeepSeek's floats. */
static inline float khronos_opencl2_base__zzprivate_stream(__global const void* streams, uint64_t i, bool half_streams) {
    return half_streams ? nn__silicon__half_to_float(((__global const uint16_t*)streams)[i]) : ((__global const float*)streams)[i];
}
static inline void khronos_opencl2_base__zzprivate_hyper_logits(__global float* lg, __global const void* streams, __global const uint16_t* fn,
                                                           uint64_t hidden, uint64_t mult, float norm_eps, bool half_streams) {
    const uint64_t lane = get_local_id(0), lanes = get_local_size(0), n = mult * hidden, rows = (2u + mult) * mult;
    const uint64_t RUN = KHRONOS_OPENCL2_BASE__ZZPRIVATE_RUN;
    for (uint64_t r = get_group_id(0); r < rows; r += get_num_groups(0)) {
        __global const uint16_t* row = fn + r * n;
        float sq = 0.0f, dot = 0.0f;
        uint64_t c = lane;
        for (; c + (RUN - 1u) * lanes < n; c += RUN * lanes) {
            float v[16], g[16];
            for (uint64_t u = 0u; u < RUN; ++u) {
                v[u] = khronos_opencl2_base__zzprivate_stream(streams, c + u * lanes, half_streams);
                g[u] = nn__silicon__half_to_float(row[c + u * lanes]);
            }
            for (uint64_t u = 0u; u < RUN; ++u) {
                sq += v[u] * v[u];
                dot += g[u] * v[u];
            }
        }
        for (; c < n; c += lanes) {
            const float v = khronos_opencl2_base__zzprivate_stream(streams, c, half_streams);
            sq += v * v;
            dot += nn__silicon__half_to_float(row[c]) * v;
        }
        const float inv = 1.0f / nn__silicon__sqrtf(nn__silicon__lanes_sum(sq) / (float)n + norm_eps);
        const float got = nn__silicon__lanes_sum(dot) * inv;
        if (lane == 0u) lg[r] = got;
    }
}
__kernel void khronos_opencl2_base__hyper_logits(ulong lg__address, ulong streams__address, ulong fn__address, uint64_t hidden, uint64_t mult,
                                            float norm_eps) {
    khronos_opencl2_base__zzprivate_hyper_logits((__global float*)lg__address, (__global const void*)streams__address,
                                            (__global const uint16_t*)fn__address, hidden, mult, norm_eps, true);
}
__kernel void khronos_opencl2_base__hyper_logits_fp32(ulong lg__address, ulong streams__address, ulong fn__address, uint64_t hidden,
                                                 uint64_t mult, float norm_eps) {
    khronos_opencl2_base__zzprivate_hyper_logits((__global float*)lg__address, (__global const void*)streams__address,
                                            (__global const uint16_t*)fn__address, hidden, mult, norm_eps, false);
}

/* ⭐ THE SCORED ROUTER — nn's `top_k_scored`: nn's `k` rounds of the work-group's two folds, each round's largest score + bias
 *   and the first index holding it, so nn's picks and nn's weights. A lane makes each of its scores once — an exponential, a
 *   logarithm and a root for √softplus — and keeps them; a pick leaves its lane's list. Up to four scores a lane of 256. */
static inline float khronos_opencl2_base__zzprivate_score(float values, uint64_t score) {   /* nn's `zzprivate_score` */
    if (score == KHRONOS_OPENCL2_BASE__ZZPRIVATE_SCORE_SIGMOID) return 1.0f / (1.0f + nn__silicon__expf(-values));
    if (score == KHRONOS_OPENCL2_BASE__ZZPRIVATE_SCORE_SOFTPLUS) return nn__silicon__sqrtf(values > 20.0f ? values : nn__silicon__logf(1.0f + nn__silicon__expf(values)));
    return values;
}
__kernel void khronos_opencl2_base__top_k_scored(ulong values__address, uint64_t stride, ulong weights__address, ulong x__address,
                                            ulong bias__address, uint64_t n, uint64_t k, float scale, uint64_t score) {
    if (get_group_id(0) != 0u) return;
    __global uint64_t* values = (__global uint64_t*)values__address;
    __global uint16_t* weights = (__global uint16_t*)weights__address;
    __global const uint16_t* x = (__global const uint16_t*)x__address;
    __global const uint16_t* bias = (__global const uint16_t*)bias__address;
    const uint64_t lane = get_local_id(0), lanes = get_local_size(0);
    float v[4];
    bool live[4];
    for (uint64_t j = 0u; j < 4u; ++j) {
        const uint64_t i = lane + j * lanes;
        v[j] = i < n ? khronos_opencl2_base__zzprivate_score(nn__silicon__half_to_float(x[i]), score) + nn__silicon__half_to_float(bias[i]) : 0.0f;
        live[j] = i < n && v[j] == v[j];
    }
    uint64_t chosen[KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROUTER_MOST];
    for (uint64_t r = 0u; r < k; ++r) {
        uint64_t best_i = n;
        float best_v = -INFINITY;
        for (uint64_t j = 0u; j < 4u; ++j)
            if (live[j] && (best_i == n || v[j] > best_v)) { best_v = v[j]; best_i = lane + j * lanes; }
        const float top = nn__silicon__lanes_max(best_v);
        const float first = nn__silicon__lanes_max(best_i != n && best_v == top ? -(float)(uint32_t)best_i : -INFINITY);
        chosen[r] = first == -INFINITY ? n : (uint64_t)(-first);
        for (uint64_t j = 0u; j < 4u; ++j)
            if (lane + j * lanes == chosen[r]) live[j] = false;
    }
    if (lane != 0u) return;
    float s[KHRONOS_OPENCL2_BASE__ZZPRIVATE_ROUTER_MOST], sum = 0.0f;
    for (uint64_t r = 0u; r < k; ++r) {
        s[r] = chosen[r] < n ? khronos_opencl2_base__zzprivate_score(nn__silicon__half_to_float(x[chosen[r]]), score) : 0.0f;
        sum += s[r];
    }
    for (uint64_t r = 0u; r < k; ++r) {
        values[r * stride] = chosen[r];
        weights[r] = nn_base__half__from_float(s[r] / (sum + 1e-20f) * scale, 0);   /* nn's router raises no overflow either */
    }
}

/* ⭐ A SITE'S `pre` AT FOUR STREAMS — nn's `nn__vector__attention_hyper_connection_pre` and `nn__vector__attention_hyper_connection_pre_fp32`: nn's body's first lane works the mix's Sinkhorn
 *   iterations out of memory, one lane's chain of divisions, while the rest collapse — 111 us of the call on the MI50, where
 *   the collapse is a few (`MEASURED`, the bench; one lane in registers still 75). Here the first work-group's sixteen
 *   lanes hold an entry of the 4×4 mix each, and a row's or a column's sum is read from the work-group's local memory,
 *   each lane adding its row's or its column's four in nn's order: each entry nn's expression in nn's order (▶ nn's
 *   `nn__hyper__zzprivate_weights`; the ROCm family's, which reads the sums by shuffles OpenCL 2.0 lacks). A half-step
 *   writes one of two places and waits once, every lane of the work-group reaching each wait — the category of nn's fold
 *   here, a `work_group_reduce_add`. The collapse is nn's loop. */
static inline void khronos_opencl2_base__zzprivate_hyper_mix4(__global float* mix, __global const float* lg, const float* pre,
                                                         __global const uint16_t* base, float s1, float s2, uint64_t iters, float epsilon,
                                                         __local float* sh) {
    const uint32_t M = KHRONOS_OPENCL2_BASE__ZZPRIVATE_MULT, lane = (uint32_t)get_local_id(0), l = lane % (M * M), i = l / M, j = l % M;
    float row[4], top = -INFINITY, sum = 0.0f;                  /* this lane's row: a softmax over its columns, plus epsilon */
    for (uint32_t c = 0u; c < M; ++c) {
        const uint32_t k = 2u * M + i * M + c;
        row[c] = lg[k] * s2 + nn__silicon__half_to_float(base[k]);
        if (row[c] > top) top = row[c];
    }
    for (uint32_t c = 0u; c < M; ++c) { row[c] = nn__silicon__expf(row[c] - top); sum += row[c]; }
    float v = row[j] / sum + epsilon;
    uint32_t at = 0u;
    for (uint64_t it = 0u; it < iters; ++it) {                  /* the columns, then — past the first — rows and columns */
        if (it != 0u) {
            if (lane < M * M) sh[at * 16u + l] = v;
            barrier(CLK_LOCAL_MEM_FENCE);
            float rs = 0.0f;
            for (uint32_t c = 0u; c < M; ++c) rs += sh[at * 16u + i * M + c];
            v /= rs + epsilon;
            at ^= 1u;
        }
        if (lane < M * M) sh[at * 16u + l] = v;
        barrier(CLK_LOCAL_MEM_FENCE);
        float cs = 0.0f;
        for (uint32_t r = 0u; r < M; ++r) cs += sh[at * 16u + r * M + j];
        v /= cs + epsilon;
        at ^= 1u;
    }
    if (lane < M * M) mix[2u * M + l] = v;
    if (lane < M) {
        mix[lane] = pre[lane];
        mix[M + lane] = 2.0f / (1.0f + nn__silicon__expf(-(lg[M + lane] * s1 + nn__silicon__half_to_float(base[M + lane]))));
    }
}
/* nn's `pre` — the weights every lane collapses with — and, by the first work-group alone, the mix. */
static inline void khronos_opencl2_base__zzprivate_hyper_pre4(float* pre, __global float* mix, __global const uint16_t* base,
                                                         __global const uint16_t* scale, uint64_t iters, float epsilon, __local float* sh) {
    const uint64_t M = KHRONOS_OPENCL2_BASE__ZZPRIVATE_MULT;
    __global const float* lg = mix + (2u + M) * M;
    const float s0 = nn__silicon__half_to_float(scale[0]), s1 = nn__silicon__half_to_float(scale[1]);
    const float s2 = nn__silicon__half_to_float(scale[2]);
    for (uint64_t i = 0u; i < M; ++i)
        pre[i] = 1.0f / (1.0f + nn__silicon__expf(-(lg[i] * s0 + nn__silicon__half_to_float(base[i])))) + epsilon;
    if (get_group_id(0) == 0u) khronos_opencl2_base__zzprivate_hyper_mix4(mix, lg, pre, base, s1, s2, iters, epsilon, sh);
}
/* GLM's, the streams halves: the collapse nn's sum in nn's order, rounded to a half as nn rounds it, its overflow in the
 *   same fault word. */
__kernel void khronos_opencl2_base__hyper_pre4(ulong out__address, ulong mix__address, ulong streams__address, ulong base__address,
                                          ulong scale__address, uint64_t hidden, uint64_t iters, float eps, ulong over__address) {
    __local float sh[32];
    __global uint16_t* out = (__global uint16_t*)out__address;
    __global const uint16_t* streams = (__global const uint16_t*)streams__address;
    __global unsigned int* over = (__global unsigned int*)over__address;
    float pre[4];
    khronos_opencl2_base__zzprivate_hyper_pre4(pre, (__global float*)mix__address, (__global const uint16_t*)base__address,
                                          (__global const uint16_t*)scale__address, iters, eps, sh);
    for (uint64_t e = get_global_id(0); e < hidden; e += get_global_size(0)) {
        float sum = 0.0f;
        for (uint64_t i = 0u; i < KHRONOS_OPENCL2_BASE__ZZPRIVATE_MULT; ++i) sum += pre[i] * nn__silicon__half_to_float(streams[i * hidden + e]);
        out[e] = nn_base__half__from_float(sum, over);
    }
}
/* DeepSeek's, the streams floats. */
__kernel void khronos_opencl2_base__hyper_pre4_fp32(ulong out__address, ulong mix__address, ulong streams__address, ulong base__address,
                                               ulong scale__address, uint64_t hidden, uint64_t iters, float eps) {
    __local float sh[32];
    __global float* out = (__global float*)out__address;
    __global const float* streams = (__global const float*)streams__address;
    float pre[4];
    khronos_opencl2_base__zzprivate_hyper_pre4(pre, (__global float*)mix__address, (__global const uint16_t*)base__address,
                                          (__global const uint16_t*)scale__address, iters, eps, sh);
    for (uint64_t e = get_global_id(0); e < hidden; e += get_global_size(0)) {
        float sum = 0.0f;
        for (uint64_t i = 0u; i < KHRONOS_OPENCL2_BASE__ZZPRIVATE_MULT; ++i) sum += pre[i] * streams[i * hidden + e];
        out[e] = sum;
    }
}

#endif /* __OPENCL_C_VERSION__ */

#if defined(__OPENCL_C_VERSION__)
/* ══ ⭐⭐ THE NIGHT'S ROWS DOORS (NN-236, NN-239, NN-240) — the AMD base's designs (▶ amd_rocm_base/overrides: `index.cuh`,
 * `convolution.cuh`, `attention.cuh`) in OpenCL C. No sub-group and no wave width assumed: a work-group of 256 lanes,
 * its local memory and its barriers, so they run wherever the family runs. Each output is nn's generic body's on the same
 * device to the bit: the same arithmetic in the same order through the family's own `dot2`, `half_to_float` and nn's
 * `to_half`. */

/* ⭐ A SPARSE ATTENTION'S CHOSEN ROWS GATHERED (NN-239) — 64 lanes a chosen row, four rows a work-group, its count and its
 *   index read once, its halves moved sixteen bytes a lane; a position past its row's count left as it was. */
__kernel void khronos_opencl2_base__gather_rows(ulong out__address, uint64_t out_row, ulong src__address, ulong index__address,
                                                uint64_t index_row, ulong counts__address, uint64_t most, uint64_t row, uint64_t rows) {
    __global uint16_t* out = (__global uint16_t*)out__address;
    __global const uint16_t* src = (__global const uint16_t*)src__address;
    __global const uint* index = (__global const uint*)index__address;
    __global const uint* counts = (__global const uint*)counts__address;
    const uint32_t lane = (uint32_t)get_local_id(0) % 64u, slot = (uint32_t)get_local_id(0) / 64u;
    const uint32_t slots = (uint32_t)get_local_size(0) / 64u;
    const uint64_t units = row / 8u;                                   /* sixteen bytes */
    for (uint64_t item = (uint64_t)get_group_id(0) * slots + slot; item < rows * most; item += (uint64_t)get_num_groups(0) * slots) {
        const uint64_t u = item / most, i = item - u * most;
        if (i >= (uint64_t)counts[u]) continue;
        __global const uint4* from = (__global const uint4*)(src + (uint64_t)index[u * index_row + i] * row);
        __global uint4* to = (__global uint4*)(out + u * out_row + i * row);
        for (uint64_t k = lane; k < units; k += 64u) to[k] = from[k];
    }
}

/* ⭐ A SHORT CONVOLUTION OVER A CHUNK'S POSITIONS (NN-240) — a lane a (position, channel), each summing as nn's lane does at
 *   that position (its input and the `count − 1` before it, the chunk's or the history's); the history a second kernel. */
__kernel void khronos_opencl2_base__convolution_steps(ulong o__address, ulong sum__address, ulong s__address, ulong w__address,
                                                      ulong made__address, ulong x__address, ulong add__address, uint width, uint count,
                                                      uint group, float scale, uint n, uint64_t made_stride, ulong over__address) {
    __global uint16_t* o = (__global uint16_t*)o__address;
    __global uint16_t* sum = (__global uint16_t*)sum__address;
    __global const uint16_t* s = (__global const uint16_t*)s__address;
    __global const uint16_t* w = (__global const uint16_t*)w__address;
    __global const uint16_t* made = (__global const uint16_t*)made__address;
    __global const uint16_t* x = (__global const uint16_t*)x__address;
    __global const uint16_t* add = (__global const uint16_t*)add__address;
    __global unsigned int* over = (__global unsigned int*)over__address;
    for (uint e = (uint)get_global_id(0); e < n * width; e += (uint)get_global_size(0)) {
        const uint p = e / width, c = e - p * width, run = group != 0u ? (c / group) * count : 0u;
        __global const uint16_t* mp = made + (group != 0u ? (uint64_t)p * made_stride : 0ul);
        const float xc = nn__silicon__half_to_float(x[e]);
        float tap = nn__silicon__half_to_float(w[c]);
        if (group != 0u) tap += nn__silicon__half_to_float(mp[run]);
        float total = tap * xc;
        for (uint lag = 1u; lag < count; ++lag) {
            tap = nn__silicon__half_to_float(w[lag * width + c]);
            if (group != 0u) tap += nn__silicon__half_to_float(mp[run + lag]);
            const uint16_t back = p >= lag ? x[e - lag * width] : s[(lag - 1u - p) * width + c];
            total += tap * nn__silicon__half_to_float(back);
        }
        const uint16_t out = nn_base__half__from_float((total + xc) * scale, over);
        o[e] = out;
        if (sum__address != 0ul)
            sum[e] = add__address != 0ul ? nn_base__half__from_float(nn__silicon__half_to_float(add[e]) + nn__silicon__half_to_float(out), over) : out;
    }
}
/* The history after the chunk, moved from the furthest row down so nothing is read after it is written. */
__kernel void khronos_opencl2_base__convolution_history(ulong s__address, ulong x__address, uint width, uint count, uint n) {
    __global uint16_t* s = (__global uint16_t*)s__address;
    __global const uint16_t* x = (__global const uint16_t*)x__address;
    for (uint c = (uint)get_global_id(0); c < width; c += (uint)get_global_size(0))
        for (uint j = count - 1u; j-- > 0u;)
            s[j * width + c] = j >= n ? s[(j - n) * width + c] : x[(n - 1u - j) * width + c];
}

/* ⭐ INKLING 2'S WINDOW OVER A CHUNK'S ROWS (NN-236) — the scores the GEMM over the run of key rows a chunk's windows read,
 *   64 by 64 a work-group, the queries and keys staged 64 halves of the head at a time, the bias's states and table rows
 *   beside; a lane 4 rows by 4 keys 16 apart, each score `dot2` over the width's pairs in order and the bias's over the
 *   rank's, joined as nn's body joins them. */
__kernel void khronos_opencl2_base__window_scores_tile(ulong p__address, uint64_t p_row, ulong q__address, ulong k__address, uint64_t kr,
                                                       ulong bq__address, ulong table__address, uint64_t last, uint64_t len0, uint64_t step,
                                                       uint64_t q_heads, uint64_t kv_heads, uint64_t head_dim, uint64_t rank, uint64_t rows) {
    __local uint qs[64][33];
    __local uint ks[64][33];
    __local uint bs[64][17];
    __local uint ts[128][17];
    __global float* p = (__global float*)p__address;
    __global const uint16_t* q = (__global const uint16_t*)q__address;
    __global const uint16_t* k = (__global const uint16_t*)k__address;
    __global const uint* bq2 = (__global const uint*)bq__address;
    __global const uint* table2 = (__global const uint*)table__address;
    const uint32_t t = (uint32_t)get_local_id(0), n = (uint32_t)get_local_size(0);
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = q_heads / kv_heads, M = rows * group, row = kv_heads * head_dim, pairs = rank / 2u, d = kr + step;
    const uint64_t longest = len0 + (rows - 1u) * step, keys = (rows - 1u) * kr + longest;
    const uint64_t mt = (M + 63u) / 64u, nt = (keys + 63u) / 64u, low = last + 1u - longest;
    const float scale = 1.0f / nn__silicon__sqrtf((float)head_dim), bias_scale = 1.0f / nn__silicon__sqrtf((float)rank);
    for (uint64_t b = get_group_id(0); b < kv_heads * mt * nt; b += get_num_groups(0)) {
        const uint64_t g = b / (mt * nt), mi = (b / nt) % mt, ni = b % nt, m0 = mi * 64u, a0 = ni * 64u;
        const uint64_t u_lo = m0 / group, u_hi = (m0 + 63u < M ? m0 + 63u : M - 1u) / group;
        if (a0 + 64u <= u_lo * kr || a0 >= u_hi * kr + len0 + u_hi * step) continue;
        const long from = (long)last + 1 - (long)len0 + (long)a0;
        long lo = from - (long)(u_hi * d), hi = from + 63 - (long)(u_lo * d);
        if (lo < (long)low) lo = (long)low;
        if (hi > (long)last) hi = (long)last;
        for (uint32_t i = t; i < 64u * (uint32_t)pairs; i += n) {
            const uint32_t r = i / (uint32_t)pairs, e = i % (uint32_t)pairs;
            const uint64_t m = m0 + r;
            bs[r][e] = m < M ? bq2[((m / group) * q_heads + g * group + m % group) * pairs + e] : 0u;
        }
        for (uint32_t i = t; hi >= lo && i < (uint32_t)(hi - lo + 1) * (uint32_t)pairs; i += n) {
            const uint32_t r = i / (uint32_t)pairs, e = i % (uint32_t)pairs;
            ts[r][e] = table2[((uint64_t)lo + r) * pairs + e];
        }
        float sum[4][4];
        for (uint32_t a = 0u; a < 4u; ++a)
            for (uint32_t j = 0u; j < 4u; ++j) sum[a][j] = 0.0f;
        for (uint64_t k0 = 0u; k0 < head_dim; k0 += 64u) {
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t i = t + n * h, r = i / 8u, c = (i % 8u) * 4u;
                uint4 qv = (uint4)(0u), kv = (uint4)(0u);
                const uint64_t m = m0 + r, a = a0 + r;
                if (m < M) qv = *(__global const uint4*)(q + ((m / group) * q_heads + g * group + m % group) * head_dim + k0 + 2u * c);
                if (a < keys) kv = *(__global const uint4*)(k + a * row + g * head_dim + k0 + 2u * c);
                qs[r][c] = qv.x; qs[r][c + 1u] = qv.y; qs[r][c + 2u] = qv.z; qs[r][c + 3u] = qv.w;
                ks[r][c] = kv.x; ks[r][c + 1u] = kv.y; ks[r][c + 2u] = kv.z; ks[r][c + 3u] = kv.w;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint32_t c = 0u; c < 32u; ++c) {
                uint qv[4], kv[4];
                for (uint32_t a = 0u; a < 4u; ++a) qv[a] = qs[tr + a][c];
                for (uint32_t j = 0u; j < 4u; ++j) kv[j] = ks[tp + 16u * j][c];
                for (uint32_t a = 0u; a < 4u; ++a)
                    for (uint32_t j = 0u; j < 4u; ++j) sum[a][j] = nn__silicon__dot2(qv[a], kv[j], sum[a][j]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint32_t a = 0u; a < 4u; ++a) {
            const uint64_t m = m0 + tr + a;
            if (m >= M) continue;
            const uint64_t u = m / group, h = g * group + m % group, first = u * kr, length = len0 + u * step;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint64_t key = a0 + tp + 16u * j;
                if (key < first || key >= first + length) continue;
                const uint32_t at = (uint32_t)(from + (long)(tp + 16u * j) - (long)(u * d) - lo);
                float bias = 0.0f;
                for (uint32_t e = 0u; e < (uint32_t)pairs; ++e) bias = nn__silicon__dot2(bs[tr + a][e], ts[at][e], bias);
                p[u * p_row + h * length + (key - first)] = sum[a][j] * scale + bias * bias_scale;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
/* …and the mix the same GEMM the other way: 64 rows by 64 elements of the head a work-group, the run's keys 32 at a time,
 *   a lane 4 rows by 4 elements 16 apart, each element one chain over its row's window in order from its first key, a key
 *   outside the window skipped. */
__kernel void khronos_opencl2_base__window_mix_tile(ulong o__address, uint64_t o_row, ulong p__address, uint64_t p_row, ulong v__address,
                                                    uint64_t kr, uint64_t len0, uint64_t step, uint64_t q_heads, uint64_t kv_heads,
                                                    uint64_t head_dim, uint64_t rows, ulong over__address) {
    __local float ps[64][33];
    __local float vs[32][65];
    __global uint16_t* o = (__global uint16_t*)o__address;
    __global const float* p = (__global const float*)p__address;
    __global const uint16_t* v = (__global const uint16_t*)v__address;
    __global unsigned int* over = (__global unsigned int*)over__address;
    const uint32_t t = (uint32_t)get_local_id(0), n = (uint32_t)get_local_size(0);
    const uint32_t tr = (t / 16u) * 4u, tp = t % 16u;
    const uint64_t group = q_heads / kv_heads, M = rows * group, row = kv_heads * head_dim;
    const uint64_t mt = (M + 63u) / 64u, et = head_dim / 64u;
    for (uint64_t b = get_group_id(0); b < kv_heads * mt * et; b += get_num_groups(0)) {
        const uint64_t g = b / (mt * et), mi = (b / et) % mt, e0 = (b % et) * 64u, m0 = mi * 64u;
        const uint64_t u_lo = m0 / group, u_hi = (m0 + 63u < M ? m0 + 63u : M - 1u) / group;
        const uint64_t start = u_lo * kr, end = u_hi * kr + len0 + u_hi * step;
        const uint64_t inner_from = u_hi * kr, inner_to = u_lo * kr + len0 + u_lo * step;
        uint64_t first[4], past[4];
        for (uint32_t a = 0u; a < 4u; ++a) {
            const uint64_t m = m0 + tr + a, u = (m < M ? m : M - 1u) / group;
            first[a] = u * kr; past[a] = m < M ? first[a] + len0 + u * step : first[a];
        }
        float acc[4][4];
        for (uint32_t a = 0u; a < 4u; ++a)
            for (uint32_t j = 0u; j < 4u; ++j) acc[a][j] = 0.0f;
        for (uint64_t pos0 = start; pos0 < end; pos0 += 32u) {
            for (uint32_t i = t; i < 64u * 32u; i += n) {
                const uint32_t r = i / 32u, c = i % 32u;
                const uint64_t m = m0 + r, key = pos0 + c;
                float wgt = 0.0f;
                if (m < M) {
                    const uint64_t u = m / group, lead = u * kr, length = len0 + u * step;
                    if (key >= lead && key < lead + length) wgt = p[u * p_row + (g * group + m % group) * length + (key - lead)];
                }
                ps[r][c] = wgt;
            }
            for (uint32_t i = t; i < 32u * 64u; i += n) {
                const uint32_t r = i / 64u, c = i % 64u;
                const uint64_t key = pos0 + r;
                vs[r][c] = key < end ? nn__silicon__half_to_float(v[key * row + g * head_dim + e0 + c]) : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            const uint32_t span = (uint32_t)(end - pos0 < 32u ? end - pos0 : 32u);
            const bool inner = pos0 >= inner_from && pos0 + span <= inner_to;
            for (uint32_t c = 0u; c < span; ++c) {
                const uint64_t key = pos0 + c;
                float pv[4], vv[4];
                for (uint32_t a = 0u; a < 4u; ++a) pv[a] = ps[tr + a][c];
                for (uint32_t j = 0u; j < 4u; ++j) vv[j] = vs[c][tp + 16u * j];
                for (uint32_t a = 0u; a < 4u; ++a) {
                    if (!inner && (key < first[a] || key >= past[a])) continue;
                    for (uint32_t j = 0u; j < 4u; ++j) acc[a][j] += pv[a] * vv[j];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (uint32_t a = 0u; a < 4u; ++a) {
            const uint64_t m = m0 + tr + a;
            if (m >= M) continue;
            const uint64_t u = m / group, h = g * group + m % group;
            for (uint32_t j = 0u; j < 4u; ++j) o[u * o_row + h * head_dim + e0 + tp + 16u * j] = nn_base__half__from_float(acc[a][j], over);
        }
    }
}

/* ⭐ nn'S SOFTMAXES WITH A SINK (NN-274) — `nn__vector__attention_softmax_sink_bias`, `nn__vector__attention_residual_sink_bias` and
 *   `nn__matrix__attention_window_softmax`, a work-group a row as nn's bodies: each score given its bias as nn's, the largest a
 *   fold of every lane's and the sink's, each term `e^(x − largest)` made by a lane a stride apart — and, a row of eight chunks
 *   or fewer, kept in local memory too —, after a wait a lane a chunk adding its terms in order, the chunks' sums added in
 *   order (▶ nn's `nn_base__attention__sum_in_order`), the sink's `e^(sink − largest)` after, then each term times
 *   `1 / sum` — or, for the residual, the largest and the sum kept. nn's terms, nn's sum and nn's quotient, so nn's bodies'
 *   bytes on this device. nn's bodies make a chunk's terms on the lane that sums it, so no lane waits for another, and a
 *   work-group's lanes but a few are idle through the whole row (▶ amd_rocm_base's twins, where that measured 21 – 28× a
 *   call). */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_CHUNK   256ul     /* nn's `NN__ATTENTION__SUM_CHUNK`, as text for the device's compiler */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED  2048u     /* the terms a work-group keeps in local memory: eight chunks */
#define KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED_AT(i) ((i) + (i) / 256u)   /* a chunk's row a float further: other banks */
static inline float khronos_opencl2_base__zzprivate_sink_softmax(__global float* ph, __global const float* bh, uint64_t from, float sink,
                                                                 uint64_t length, bool divide, float* largest, __local float* staged,
                                                                 __local float* sums) {
    const uint64_t t = get_local_id(0), n = get_local_size(0);
    float top = sink;
    for (uint64_t i = t; i < length; i += n) {
        if (bh != 0 && i >= from) ph[i] = ph[i] + bh[i - from];
        if (ph[i] > top) top = ph[i];
    }
    top = work_group_reduce_max(top);
    const bool kept = length <= KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED;
    for (uint64_t i = t; i < length; i += n) {
        const float e = nn__silicon__expf(ph[i] - top);
        ph[i] = e;
        if (kept) staged[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED_AT(i)] = e;
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);    /* every term written */
    const uint64_t chunks = (length + KHRONOS_OPENCL2_BASE__ZZPRIVATE_CHUNK - 1ul) / KHRONOS_OPENCL2_BASE__ZZPRIVATE_CHUNK;
    float total = 0.0f;
    for (uint64_t r0 = 0ul; r0 < chunks; r0 += n) {
        const uint64_t c = r0 + t;
        if (c < chunks) {
            const uint64_t c0 = c * KHRONOS_OPENCL2_BASE__ZZPRIVATE_CHUNK, c1 = length - c0 < KHRONOS_OPENCL2_BASE__ZZPRIVATE_CHUNK ? length : c0 + KHRONOS_OPENCL2_BASE__ZZPRIVATE_CHUNK;
            float part = 0.0f;
            if (kept) for (uint64_t i = c0; i < c1; ++i) part = part + staged[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED_AT(i)];
            else for (uint64_t i = c0; i < c1; ++i) part = part + ph[i];
            sums[t] = part;
        }
        barrier(CLK_LOCAL_MEM_FENCE);                           /* the round's sums written */
        const uint64_t m = chunks - r0 < n ? chunks - r0 : n;
        for (uint64_t k = 0ul; k < m; ++k) total = nn_base__attention__sum_in_order(total, r0 + k, sums[k]);
        barrier(CLK_LOCAL_MEM_FENCE);                           /* read before the next round's, or the next row's, are written */
    }
    const float sum = total + nn__silicon__expf(sink - top);
    if (divide) {
        const float inv = 1.0f / sum;
        for (uint64_t i = t; i < length; i += n) ph[i] *= inv;
    }
    *largest = top;
    return sum;
}
__kernel void khronos_opencl2_base__softmax_sink_bias(ulong p__address, ulong bias__address, ulong sink__address, uint64_t rows, uint64_t length) {
    __local float staged[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED + KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED / 256u];
    __local float sums[256];
    __global float* p = (__global float*)p__address;
    __global const float* bias = (__global const float*)bias__address;
    __global const uint16_t* sink = (__global const uint16_t*)sink__address;
    float top;
    for (uint64_t r = get_group_id(0); r < rows; r += get_num_groups(0))
        (void)khronos_opencl2_base__zzprivate_sink_softmax(p + r * length, bias + r * length, 0ul, nn__silicon__half_to_float(sink[r]), length, true,
                                                          &top, staged, sums);
}
__kernel void khronos_opencl2_base__window_softmax(ulong p__address, uint64_t p_row, ulong sink__address, uint64_t sink_row, uint64_t len0,
                                                  uint64_t step, uint64_t heads, uint64_t rows) {
    __local float staged[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED + KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED / 256u];
    __local float sums[256];
    __global float* p = (__global float*)p__address;
    __global const uint16_t* sink = (__global const uint16_t*)sink__address;
    float top;
    for (uint64_t b = get_group_id(0); b < rows * heads; b += get_num_groups(0)) {
        const uint32_t u = (uint32_t)b / (uint32_t)heads, h = (uint32_t)b - u * (uint32_t)heads;
        const uint64_t length = len0 + (uint64_t)u * step;
        (void)khronos_opencl2_base__zzprivate_sink_softmax(p + u * p_row + h * length, 0, 0ul, nn__silicon__half_to_float(sink[u * sink_row + h]),
                                                          length, true, &top, staged, sums);
    }
}
__kernel void khronos_opencl2_base__residual_sink_bias(ulong p__address, ulong res__address, ulong bias__address, ulong sink__address,
                                                      uint64_t q_heads, uint64_t D, uint64_t first, uint64_t length) {
    __local float staged[KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED + KHRONOS_OPENCL2_BASE__ZZPRIVATE_STAGED / 256u];
    __local float sums[256];
    __global float* p = (__global float*)p__address;
    __global float* residual = (__global float*)res__address;
    __global const float* bias = (__global const float*)bias__address;
    __global const uint16_t* sink = (__global const uint16_t*)sink__address;
    for (uint64_t h = get_group_id(0); h < q_heads; h += get_num_groups(0)) {
        float top;
        const float sum = khronos_opencl2_base__zzprivate_sink_softmax(p + h * length, bias + h * (length - first), first,
                                                                      nn__silicon__half_to_float(sink[h]), length, false, &top, staged, sums);
        if (get_local_id(0) == 0u) {
            residual[h * (D + 2ul)] = top;
            residual[h * (D + 2ul) + 1ul] = sum;
        }
    }
}
#endif /* __OPENCL_C_VERSION__ */

#endif /* SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL2_BASE_OVERRIDES_KERNELS_CUH */
