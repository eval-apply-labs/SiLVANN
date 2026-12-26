#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_INT8_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_INT8_CUH
/* ══ fastGEMMint8 AND fastGEMVint8 (NN-314) — tqint8 × tqint8 BY `v_dot4_i32_i8`, nn's BYTES — amd_rocm_base ══════════════
 * nn's int8 doors (`nn/gpu/kernels/kernels.cuh`, `nn__matrix__zzprivate_fast_int8` and the GEMV forms after it): `x` in tqint8,
 *   one scale a vector (`s_a = m / 127`, each value `x · (127 / m)` rounded half away from zero); the weights the codes' int8
 *   levels, `round(127 · level)`, and the row's `s_b = s_r / 127`; one int32 sum, exact in any order; the answer
 *   `half((s_b · s_a) · sum)`, or onto the downs' running fp32 sum `acc + answer · w`, each step rounded by itself.
 * The MI50 (gfx906) has no matrix cores: its int8 instruction is `v_dot4_i32_i8`, four products onto an int32 a lane, twice
 *   `v_dot2_f32_f16`'s products an instruction. The integer sums are exact whatever the order, so the tile may cut a sum
 *   any way it likes; the float steps after it are nn's own functions in nn's order, so every answer is nn's bytes.
 *   · tq8 is staged once a card as its int8 levels (▶ `int8_levels`, kept by sys.cuh's table and dropped with its codes'
 *     memory); tq4 stays four bits in memory and is turned into int8 levels where the tile or the lane brings it on chip,
 *     four codes a `v_perm_b32` pair against nn's 4-bit int8 table (▶ kernels.cuh's `levels4`).
 *   · the GEMM: a pass quantises each pair's row of `x` once a call (▶ `int8_quantise`), then a block a tile of 128 matrix
 *     rows by 64 pairs, 64 columns a slice through shared memory, each lane 8 rows by 4 pairs of int32 sums.
 *   · the GEMV: every block quantises `x` into its own shared memory (no pass before, no launch more), then a wave a row,
 *     a lane every 64th word of it — the whole wave reading a row's bytes side by side.
 * Each answer falls back to nn's own body where its fit test fails, so the door gives nn's bytes either way. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdint.h>
#include "kernels.cuh"      /* what the overrides share: the 4-bit levels by `v_perm_b32`, the dot, the half an output holds */

#define AMD_ROCM_BASE__ZZPRIVATE_I8_TR   128u     /* the GEMM tile's matrix rows */
#define AMD_ROCM_BASE__ZZPRIVATE_I8_TP   64u      /* …and its pairs */
#define AMD_ROCM_BASE__ZZPRIVATE_I8_KT   64u      /* the columns a slice */
#define AMD_ROCM_BASE__ZZPRIVATE_I8_KEEP 32768u   /* the most columns the GEMV holds in a block's shared memory */

/* `SILVANN_AMD_ARM_SAY=1` (internal): a product the int8 or fast float doors did not take, said on stderr with its reason —
 *   the first 64 such calls — so a model's run shows which of its sites stayed on another path. */
static inline void amd_rocm_base__zzpackage_arm_say(const char* door, const char* why, uint64_t d, uint64_t columns, const void* codes, const void* values) {
    (void)door; (void)why; (void)d; (void)columns; (void)codes; (void)values;
}

/* ── THE STAGED tq8 LEVELS ───────────────────────────────────────────────────────────────────────────────────────── */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_int8_stage8(uint32_t* levels, const uint32_t* codes, uint64_t words) {
    const int8_t* table = nn_base__turboquant__levels_int8(8u);
    for (uint64_t i = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); i < words;
         i += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        const uint32_t c = codes[i];
        levels[i] = (uint32_t)(uint8_t)table[c & 0xFFu] | ((uint32_t)(uint8_t)table[(c >> 8) & 0xFFu] << 8)
                  | ((uint32_t)(uint8_t)table[(c >> 16) & 0xFFu] << 16) | ((uint32_t)(uint8_t)table[c >> 24] << 24);
    }
}
/* The int8 levels of `rows` × `columns` tq8 codes at `codes` on the bound card, staged by the first call that asks; 0 where
 *   they cannot be made (the card's memory full, the table full), and the caller then takes nn's body. */
static inline const uint8_t* amd_rocm_base__zzprivate_int8_levels(const uint8_t* codes, uint64_t rows, uint64_t columns) {
    int device = -1;
    (void)hipGetDevice(&device);
    const uint8_t* found = 0;
    amd_rocm_base__zzpackage_blocked_take();
    for (uint32_t i = 0u; i < amd_rocm_base__zzpackage_levels_count && !found; ++i) {
        const amd_rocm_base__levels_copy* c = &amd_rocm_base__zzpackage_levels[i];
        if (c->codes == (uint64_t)(uintptr_t)codes && c->rows == rows && c->columns == columns && c->device == device) found = (const uint8_t*)c->levels;
    }
    if (!found && amd_rocm_base__zzpackage_levels_count < AMD_ROCM_BASE__ZZPACKAGE_LEVELS_MOST) {
        void* made = 0;
        if (hipMalloc(&made, rows * columns) == hipSuccess) {
            const uint64_t words = rows * columns / 4u;
            const uint32_t* from = (const uint32_t*)(const void*)codes;
            uint32_t* to = (uint32_t*)made;
            void* args[] = { &to, &from, (void*)&words };
            const uint64_t want = (words + 255u) / 256u;
            nn__silicon__launch((const void*)amd_rocm_base__zzprivate_int8_stage8, "amd_rocm_base__zzprivate_int8_stage8",
                                want < 4096u ? (uint32_t)want : 4096u, 256u, args, 0, 3u);
            amd_rocm_base__levels_copy c = { (uint64_t)(uintptr_t)codes, rows, columns, device, made };
            amd_rocm_base__zzpackage_levels[amd_rocm_base__zzpackage_levels_count++] = c;
            amd_rocm_base__zzpackage_levels_bytes += rows * columns;
            found = (const uint8_t*)made;
        }
    }
    amd_rocm_base__zzpackage_blocked_give();
    return found;
}

/* ── THE QUANTISING PASS: a block a pair, its row of `x` in tqint8 and its largest magnitude ───────────────────────── */
/* The largest magnitude of `n` halves at `x`, as nn's body takes it (a half's bits less its sign, no infinity or NaN), every
 *   lane of the block answered; `parts` a word a wave of shared memory. Eight halves a lane at a time where `x` is on 16 bytes. */
static __device__ inline uint32_t amd_rocm_base__zzprivate_int8_largest(const uint16_t* x, uint64_t n, uint32_t* parts) {
    const uint32_t t = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    uint32_t most = 0u;
    if (((uint64_t)(uintptr_t)x) % 16u == 0u && n % 8u == 0u) {
        for (uint64_t c = t; c < n / 8u; c += lanes) {
            const uint4 v = ((const uint4*)(const void*)x)[c];
            const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t a = w[e] & 0x7FFFu, b = (w[e] >> 16) & 0x7FFFu;
                if (a > most && a < 0x7C00u) most = a;
                if (b > most && b < 0x7C00u) most = b;
            }
        }
    } else {
        for (uint64_t c = t; c < n; c += lanes) {
            const uint32_t m = (uint32_t)x[c] & 0x7FFFu;
            if (m > most && m < 0x7C00u) most = m;
        }
    }
    for (uint32_t o = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; o > 0u; o >>= 1) {
        const uint32_t other = (uint32_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((int)most, (int)o);
        most = other > most ? other : most;
    }
    __syncthreads();                                         /* a staging wait: `parts` read by the call before */
    if (t % AMD_ROCM_BASE__ZZPRIVATE_WAVE == 0u) parts[t / AMD_ROCM_BASE__ZZPRIVATE_WAVE] = most;
    __syncthreads();
    most = 0u;
    for (uint32_t w = 0u; w < lanes / AMD_ROCM_BASE__ZZPRIVATE_WAVE; ++w) most = parts[w] > most ? parts[w] : most;
    return most;
}
/* Four values' integers, as one word of four int8, by nn's rule. */
static __device__ inline uint32_t amd_rocm_base__zzprivate_int8_four(uint32_t low, uint32_t high, float inverse) {
    return (uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise((uint16_t)(low & 0xFFFFu), inverse)
         | ((uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise((uint16_t)(low >> 16), inverse) << 8)
         | ((uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise((uint16_t)(high & 0xFFFFu), inverse) << 16)
         | ((uint32_t)(uint8_t)(int8_t)nn_base__expert__int8_vector_quantise((uint16_t)(high >> 16), inverse) << 24);
}
/* `n` halves at `x` (n a multiple of 8) as int8 words at `q`, eight a lane at a time, by `inverse`. */
static __device__ inline void amd_rocm_base__zzprivate_int8_write(uint32_t* q, const uint16_t* x, uint64_t n, float inverse) {
    const uint32_t t = (uint32_t)nn__silicon__lane(), lanes = (uint32_t)nn__silicon__lanes();
    if (((uint64_t)(uintptr_t)x) % 16u == 0u) {
        for (uint64_t c = t; c < n / 8u; c += lanes) {
            const uint4 v = ((const uint4*)(const void*)x)[c];
            q[2u * c] = amd_rocm_base__zzprivate_int8_four(v.x, v.y, inverse);
            q[2u * c + 1u] = amd_rocm_base__zzprivate_int8_four(v.z, v.w, inverse);
        }
    } else {
        for (uint64_t c = t; c < n / 4u; c += lanes)
            q[c] = amd_rocm_base__zzprivate_int8_four((uint32_t)x[4u * c] | ((uint32_t)x[4u * c + 1u] << 16),
                                                      (uint32_t)x[4u * c + 2u] | ((uint32_t)x[4u * c + 3u] << 16), inverse);
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_int8_quantise(uint32_t* q, uint32_t* largest, const uint16_t* values,
                                                                                            const uint32_t* rows, uint64_t count, uint64_t columns) {
    __shared__ uint32_t parts[16];
    for (uint64_t j = nn__silicon__block(); j < count; j += nn__silicon__blocks()) {
        const uint16_t* x = values + (uint64_t)rows[2u * j] * columns;
        const uint32_t most = amd_rocm_base__zzprivate_int8_largest(x, columns, parts);
        amd_rocm_base__zzprivate_int8_write(q + j * (columns / 4u), x, columns, nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(most)));
        if (nn__silicon__lane() == 0u) largest[j] = most;
    }
}

/* ── THE CALL'S ROOM: the quantised pairs and their largest, a buffer a thread grown as calls ask ─────────────────────── */
static inline uint8_t* amd_rocm_base__zzprivate_int8_room(uint64_t bytes) {
    static thread_local uint8_t* room = 0;
    static thread_local uint64_t held = 0u;
    static thread_local int on = -1;
    int device = -1;
    (void)hipGetDevice(&device);
    if (room != 0 && (held < bytes || on != device)) {
        if (on == device) (void)hipFree(room);         /* another device's room is that device's own: it stays */
        room = 0; held = 0u;
    }
    if (room == 0) {
        const uint64_t want = bytes < (1ull << 20) ? (1ull << 20) : bytes + bytes / 4u;
        void* made = 0;
        if (hipMalloc(&made, want) != hipSuccess) return 0;
        room = (uint8_t*)made; held = want; on = device;
    }
    return room;
}

/* ══ ⭐⭐ THE GEMM TILE ═══════════════════════════════════════════════════════════════════════════════════════════════════
 * A job is up to twelve matrices at one width (a call's groups, or one matrix), each its own tiles (`first`): a block a tile of
 *   128 rows by 64 pairs, the 256 lanes 16 by 16, lane (tx, ty) summing rows tx + 16 i (i < 8) by pairs ty + 16 c (c < 4), so the
 *   sixteen lanes a wave writes one pair's answers side by side. A slice of 64 columns of the tile's rows (their int8 levels;
 *   at 4 bits their codes turned into levels as they are staged) and of its pairs' quantised rows goes through shared memory,
 *   a row 16 words and 4 of padding so a lane's four-word reads meet no other row's banks; the next slice's loads are issued
 *   before this slice's sums. Each block takes its slices from a place of its own (`(b · 7) mod slices`) on: the matrices'
 *   rows lie a power of two of bytes apart, and every block starting at the first slice read one memory channel at a time
 *   (`MEASURED` the prototype, 2,048 × 4,096 × 512 at 8 bits: 854 us in order, 374 us rotated). The sums are integers, so
 *   their order changes nothing.
 * ⛳ THE BARRIERS are the tile's staging waits, every lane reaching each: before a slice is written, and after. */
typedef struct amd_rocm_base__int8_job {
    uint64_t codes[NN__EXPERT_GROUPS__MAX], luts[NN__EXPERT_GROUPS__MAX], out_rows[NN__EXPERT_GROUPS__MAX];
    uint64_t out_at[NN__EXPERT_GROUPS__MAX], pairs_at[NN__EXPERT_GROUPS__MAX], pairs[NN__EXPERT_GROUPS__MAX], first[NN__EXPERT_GROUPS__MAX + 1];
    uint64_t stride[NN__EXPERT_GROUPS__MAX];            /* a pair's out row apart: the matrix's rows, or a caller's own stride */
    uint64_t sums_at[NN__EXPERT_GROUPS__MAX + 1];       /* where each matrix's int32 sums start in `sums`, `pairs · out_rows` each */
    uint64_t count, cols, splits;                       /* `splits` the parts a tile's slices are cut into (▶ `int8_launch`) */
    int32_t* sums;                                      /* the parts' sums, added here as integers where `splits` is over 1 */
    uint16_t* out; float* acc; const uint32_t* q; const uint32_t* largest; const uint32_t* rows; const uint16_t* w; unsigned int* over;
} amd_rocm_base__int8_job;

/* ⭐ ON THE MATRIX CORES — gfx90a, gfx942 and gfx950: a slice's int8 products by the card's integer MFMA, 16 rows by 16 pairs
 *   an instruction, in place of each lane's 8 rows by 4 pairs of `v_dot4`. The staging is the dot tile's, and so are the float
 *   steps after the sums. A wave takes 32 of the tile's rows by its 64 pairs: two row blocks by four pair blocks, eight int32
 *   accumulators of four. A lane holds A's row `l % 16` and B's pair `l % 16`, both at the same bytes of the slice — `K / 4` of
 *   them from byte `(l / 16) · K / 4` of the instruction's `K` — and D's rows `4 (l / 16) ..` at pair `l % 16` (AMD's layout
 *   for 16 × 16 × K). REASONED: the int32 sums are exact in any order and A and B take the same bytes a lane, so each sum is
 *   the dot tile's integer, and each answer its bytes. The instruction a card has:
 *   · gfx950 `v_mfma_i32_16x16x64_i8`, 16 bytes a lane (K 64, a slice in one);
 *   · gfx942 `v_mfma_i32_16x16x32_i8`, 8 bytes a lane (K 32, a slice in two);
 *   · gfx90a `v_mfma_i32_16x16x16i8`, 4 bytes a lane (K 16, a slice in four).
 *   0 elsewhere: the MI50 (gfx906) and every other target keep the dot tile. */
#if defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
#define AMD_ROCM_BASE__ZZPRIVATE_I8_MFMA 1
typedef int amd_rocm_base__int8_matrix_sums __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
#define AMD_ROCM_BASE__ZZPRIVATE_I8_STEP 16u        /* the words of a row one instruction takes */
#elif defined(__gfx942__)
#define AMD_ROCM_BASE__ZZPRIVATE_I8_STEP 8u
#else
#define AMD_ROCM_BASE__ZZPRIVATE_I8_STEP 4u
#endif
/* One instruction: `a` and `x` the lane's words of A's row and B's pair at this step, `STEP / 4` of each. */
static __device__ inline amd_rocm_base__int8_matrix_sums amd_rocm_base__zzprivate_int8_matrix(const uint32_t* a, const uint32_t* x,
                                                                                            amd_rocm_base__int8_matrix_sums c) {
#if defined(__gfx950__)
    const uint4 av = *(const uint4*)(const void*)a, xv = *(const uint4*)(const void*)x;
    const amd_rocm_base__int8_matrix_sums A = { (int)av.x, (int)av.y, (int)av.z, (int)av.w }, B = { (int)xv.x, (int)xv.y, (int)xv.z, (int)xv.w };
    return __builtin_amdgcn_mfma_i32_16x16x64_i8(A, B, c, 0, 0, 0);
#elif defined(__gfx942__)
    const uint2 av = *(const uint2*)(const void*)a, xv = *(const uint2*)(const void*)x;
    const long A = (long)((uint64_t)av.x | ((uint64_t)av.y << 32)), B = (long)((uint64_t)xv.x | ((uint64_t)xv.y << 32));
    return __builtin_amdgcn_mfma_i32_16x16x32_i8(A, B, c, 0, 0, 0);
#else
    return __builtin_amdgcn_mfma_i32_16x16x16i8((int)a[0], (int)x[0], c, 0, 0, 0);
#endif
}
#else
#define AMD_ROCM_BASE__ZZPRIVATE_I8_MFMA 0
#endif

template <uint32_t D>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_int8_tile(const amd_rocm_base__int8_job* jp) {
    const amd_rocm_base__int8_job& j = *jp;
    const uint32_t TR = AMD_ROCM_BASE__ZZPRIVATE_I8_TR, TP = AMD_ROCM_BASE__ZZPRIVATE_I8_TP, KT = AMD_ROCM_BASE__ZZPRIVATE_I8_KT;
    const uint32_t RT = TR / 16u, PT = TP / 16u, KW = KT / 4u, SW = KW + 4u;
    __shared__ uint32_t ws[AMD_ROCM_BASE__ZZPRIVATE_I8_TR * (AMD_ROCM_BASE__ZZPRIVATE_I8_KT / 4u + 4u)];
    __shared__ uint32_t xs[AMD_ROCM_BASE__ZZPRIVATE_I8_TP * (AMD_ROCM_BASE__ZZPRIVATE_I8_KT / 4u + 4u)];
    const uint32_t t = (uint32_t)nn__silicon__lane(), tx = t % 16u, ty = t / 16u;
    uint32_t lev[4] = { 0u, 0u, 0u, 0u };
    if (D == 4u) amd_rocm_base__zzpackage_levels_int8(lev);
    const uint64_t cols = j.cols, slices = cols / KT;
    /* the staging's loads a lane: `x` 64 pairs × 64 bytes, a 16-byte load each (one a lane); the matrix 128 rows × 64 bytes at 8
     *   bits (two a lane) or × 32 bytes of codes at 4 bits (one a lane) */
    const uint32_t XU = 1u, WU = D == 8u ? 2u : 1u;
    for (uint64_t bp = nn__silicon__block(); bp < j.first[j.count] * j.splits; bp += nn__silicon__blocks()) {
        const uint64_t b = bp / j.splits, part = bp % j.splits;      /* the tile, and the part of its slices */
        uint64_t i = 0u;
        while (b >= j.first[i + 1u]) ++i;
        const uint64_t tiles_p = (j.pairs[i] + TP - 1u) / TP, local = b - j.first[i];
        const uint64_t r0 = (local / tiles_p) * TR, p0 = (local % tiles_p) * TP;
        const uint64_t out_rows = j.out_rows[i], pairs = j.pairs[i], pair_base = j.pairs_at[i];
        const uint8_t* codes = (const uint8_t*)(uintptr_t)j.codes[i];
        const uint64_t row_bytes = D == 8u ? cols : cols / 2u;
#if AMD_ROCM_BASE__ZZPRIVATE_I8_MFMA
        /* a wave's 32 rows (two blocks of 16) by the tile's 64 pairs (four blocks of 16) */
        const uint32_t mw = t / 64u, ml = t % 64u, mi = ml % 16u, mk = ml / 16u;
        amd_rocm_base__int8_matrix_sums mf[2][4];
#pragma unroll
        for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) mf[a][c] = amd_rocm_base__int8_matrix_sums{ 0, 0, 0, 0 };
#else
        int32_t sum[AMD_ROCM_BASE__ZZPRIVATE_I8_TR / 16u][AMD_ROCM_BASE__ZZPRIVATE_I8_TP / 16u];
#pragma unroll
        for (uint32_t a = 0u; a < RT; ++a)
#pragma unroll
            for (uint32_t c = 0u; c < PT; ++c) sum[a][c] = 0;
#endif
        uint4 xr[1], wr[2];
        /* where each of the lane's loads reads: its row (or pair), whether it is in the tile, its 16 bytes' place in the slice */
        const uint32_t xp = t / 4u, xc = t % 4u;
        const bool xok = p0 + xp < pairs;
        const uint32_t* xrow = j.q + (pair_base + p0 + (xok ? xp : 0u)) * (cols / 4u);
        uint32_t wrow_at[2] = { 0u, 0u }, wc[2] = { 0u, 0u };
        bool wok[2] = { false, false };
#pragma unroll
        for (uint32_t h = 0u; h < WU; ++h) {
            const uint32_t e = t + 256u * h;
            wrow_at[h] = D == 8u ? e / 4u : e / 2u;
            wc[h] = D == 8u ? e % 4u : e % 2u;
            wok[h] = r0 + wrow_at[h] < out_rows;
        }
        auto fetch = [&](uint64_t k0) {
            xr[0] = xok ? *(const uint4*)(const void*)(xrow + k0 / 4u + 4u * xc) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (uint32_t h = 0u; h < WU; ++h)
                wr[h] = wok[h] ? *(const uint4*)(const void*)(codes + (r0 + wrow_at[h]) * row_bytes + (D == 8u ? k0 : k0 / 2u) + 16u * wc[h])
                               : make_uint4(0u, 0u, 0u, 0u);
        };
        auto store = [&]() {
            uint32_t* xd = xs + xp * SW + 4u * xc;
            xd[0] = xr[0].x; xd[1] = xr[0].y; xd[2] = xr[0].z; xd[3] = xr[0].w;
#pragma unroll
            for (uint32_t h = 0u; h < WU; ++h) {
                if (D == 8u) {
                    uint32_t* wd = ws + wrow_at[h] * SW + 4u * wc[h];
                    wd[0] = wr[h].x; wd[1] = wr[h].y; wd[2] = wr[h].z; wd[3] = wr[h].w;
                } else {
                    uint32_t* wd = ws + wrow_at[h] * SW + 8u * wc[h];
                    const uint32_t c4[4] = { wr[h].x, wr[h].y, wr[h].z, wr[h].w };
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        wd[2u * e] = amd_rocm_base__zzpackage_levels4(lev, c4[e] & 0xFFFFu);
                        wd[2u * e + 1u] = amd_rocm_base__zzpackage_levels4(lev, c4[e] >> 16);
                    }
                }
            }
        };
        (void)XU;
        const uint64_t low = part * slices / j.splits, high = (part + 1u) * slices / j.splits, mine = high - low;
        const uint64_t start = low + (b * 7u) % mine;
        fetch(start * KT);
        for (uint64_t s = 0u; s < mine; ++s) {
            __syncthreads();                                 /* a staging wait: the slice before read by every lane */
            store();
            __syncthreads();                                 /* a staging wait: this slice written by every lane */
            if (s + 1u < mine) { uint64_t next = start + s + 1u; if (next >= high) next -= mine; fetch(next * KT); }
#if AMD_ROCM_BASE__ZZPRIVATE_I8_MFMA
#pragma unroll
            for (uint32_t k = 0u; k < KW; k += AMD_ROCM_BASE__ZZPRIVATE_I8_STEP) {
                const uint32_t kl = k + mk * (AMD_ROCM_BASE__ZZPRIVATE_I8_STEP / 4u);
#pragma unroll
                for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
                    for (uint32_t c = 0u; c < 4u; ++c)
                        mf[a][c] = amd_rocm_base__zzprivate_int8_matrix(ws + (32u * mw + 16u * a + mi) * SW + kl, xs + (16u * c + mi) * SW + kl, mf[a][c]);
            }
#else
#pragma unroll
            for (uint32_t k = 0u; k < KW; k += 4u) {
                uint4 a[AMD_ROCM_BASE__ZZPRIVATE_I8_TR / 16u], x[AMD_ROCM_BASE__ZZPRIVATE_I8_TP / 16u];
#pragma unroll
                for (uint32_t r = 0u; r < RT; ++r) a[r] = *(const uint4*)(const void*)(ws + (tx + 16u * r) * SW + k);
#pragma unroll
                for (uint32_t c = 0u; c < PT; ++c) x[c] = *(const uint4*)(const void*)(xs + (ty + 16u * c) * SW + k);
#pragma unroll
                for (uint32_t r = 0u; r < RT; ++r)
#pragma unroll
                    for (uint32_t c = 0u; c < PT; ++c) {
                        sum[r][c] = amd_rocm_base__zzpackage_dot4(a[r].x, x[c].x, sum[r][c]);
                        sum[r][c] = amd_rocm_base__zzpackage_dot4(a[r].y, x[c].y, sum[r][c]);
                        sum[r][c] = amd_rocm_base__zzpackage_dot4(a[r].z, x[c].z, sum[r][c]);
                        sum[r][c] = amd_rocm_base__zzpackage_dot4(a[r].w, x[c].w, sum[r][c]);
                    }
            }
#endif
        }
#if AMD_ROCM_BASE__ZZPRIVATE_I8_MFMA
        if (j.splits > 1u) {   /* a part's sums onto the tile's (▶ `int8_finish`) */
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint64_t p = p0 + 16u * c + mi;
                if (p >= pairs) continue;
#pragma unroll
                for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        const uint64_t row = r0 + 32u * mw + 16u * a + 4u * mk + e;
                        if (row < out_rows) atomicAdd(j.sums + j.sums_at[i] + p * out_rows + row, mf[a][c][e]);
                    }
            }
        } else {   /* nn's float steps as below, on the lane's sums: rows `32 · wave + 16 a + 4 (l / 16) + e`, pairs `16 c + l % 16` */
            const uint8_t* lut = (const uint8_t*)(uintptr_t)j.luts[i];
            float row_scale[2][4];
#pragma unroll
            for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    const uint64_t row = r0 + 32u * mw + 16u * a + 4u * mk + e;
                    row_scale[a][e] = row < out_rows ? nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)lut[row * 2u] | ((uint32_t)lut[row * 2u + 1u] << 8))) : 0.0f;
                }
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint64_t p = p0 + 16u * c + mi;
                if (p >= pairs) continue;
                const uint64_t pair = pair_base + p;
                const float vector_scale = nn_base__matrix__fast_int8_scale(j.largest[pair]);
                const uint64_t at = j.out_at[i] + (uint64_t)j.rows[2u * pair + 1u] * j.stride[i];
                const float weight = j.acc ? nn__silicon__half_to_float(j.w[j.rows[2u * pair]]) : 0.0f;
#pragma unroll
                for (uint32_t a = 0u; a < 2u; ++a)
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        const uint64_t row = r0 + 32u * mw + 16u * a + 4u * mk + e;
                        if (row >= out_rows) continue;
                        const float answer = nn_base__matrix__fast_int8_answer(mf[a][c][e], row_scale[a][e], vector_scale);
                        if (j.acc) j.acc[at + row] = nn_base__float__add(j.acc[at + row], nn_base__float__multiply(answer, weight));
                        else j.out[at + row] = amd_rocm_base__zzpackage_to_half(answer, j.over);
                    }
            }
        }
#else
        if (j.splits > 1u) {   /* a part's sums onto the tile's (▶ `int8_finish`) */
            for (uint32_t c = 0u; c < PT; ++c) {
                const uint64_t p = p0 + ty + 16u * c;
                if (p >= pairs) continue;
                for (uint32_t r = 0u; r < RT; ++r) {
                    const uint64_t row = r0 + tx + 16u * r;
                    if (row < out_rows) atomicAdd(j.sums + j.sums_at[i] + p * out_rows + row, sum[r][c]);
                }
            }
            continue;
        }
        /* nn's float steps: `s_b` a row, `s_a` a pair, `(s_b · s_a) · sum`, then the half or the running sum */
        float row_scale[AMD_ROCM_BASE__ZZPRIVATE_I8_TR / 16u];
#pragma unroll
        for (uint32_t r = 0u; r < RT; ++r) {
            const uint64_t row = r0 + tx + 16u * r;
            const uint8_t* lut = (const uint8_t*)(uintptr_t)j.luts[i];
            row_scale[r] = row < out_rows ? nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)lut[row * 2u] | ((uint32_t)lut[row * 2u + 1u] << 8))) : 0.0f;
        }
#pragma unroll
        for (uint32_t c = 0u; c < PT; ++c) {
            const uint64_t p = p0 + ty + 16u * c;
            if (p >= pairs) continue;
            const uint64_t pair = pair_base + p;
            const float vector_scale = nn_base__matrix__fast_int8_scale(j.largest[pair]);
            const uint64_t at = j.out_at[i] + (uint64_t)j.rows[2u * pair + 1u] * j.stride[i];
            const float weight = j.acc ? nn__silicon__half_to_float(j.w[j.rows[2u * pair]]) : 0.0f;
#pragma unroll
            for (uint32_t r = 0u; r < RT; ++r) {
                const uint64_t row = r0 + tx + 16u * r;
                if (row >= out_rows) continue;
                const float answer = nn_base__matrix__fast_int8_answer(sum[r][c], row_scale[r], vector_scale);
                if (j.acc) j.acc[at + row] = nn_base__float__add(j.acc[at + row], nn_base__float__multiply(answer, weight));
                else j.out[at + row] = amd_rocm_base__zzpackage_to_half(answer, j.over);
            }
        }
#endif
    }
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_int8_tile8(amd_rocm_base__int8_job j) {
    amd_rocm_base__zzprivate_int8_tile<8u>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_int8_tile4(amd_rocm_base__int8_job j) {
    amd_rocm_base__zzprivate_int8_tile<4u>(&j);
}

/* ══ ⭐⭐ THE WIDE TILE ON THE MATRIX CORES (NN-321) ═══════════════════════════════════════════════════════════════════════
 * A block `64 · MB` matrix rows by 128 pairs — MB 2, 128 rows: `MEASURED` the MI350X (the NN-321 record, `peak_c7_*`), 128
 *   rows 1.0 – 1.7 times 256's rate on every shape of the GEMM timer, 256 rows' 275 registers a lane leaving one wave a SIMD —
 *   its four waves two by two, each `32 · MB` rows by 64 pairs, by the 32 × 32 integer MFMA (gfx950
 *   `v_mfma_i32_32x32x32_i8`, gfx942 `…_32x32x16_i8`, gfx90a `…_32x32x8i8`): MB × 2 accumulators of sixteen int32 a lane. A slice
 *   is 128 columns, through shared memory as the narrow tile's (a row 32 words and 4 of padding), the next slice's loads issued
 *   before this slice's products. The instruction's A is the pairs and its B the matrix rows: a lane holds A's pair and B's row
 *   `l % 32`, at the same bytes of the instruction's `K` from byte `(l / 32) · K / 2`, and D's pairs `8 (i / 4) + 4 (l / 32) + i % 4`
 *   at row `l % 32` — `MEASURED` the MI350X, a one-hot probe through the gfx950 builtin, 140 of 140 places as assumed
 *   (`probe32.cpp`, the NN-321 record). REASONED, as the narrow tile:
 *   the int32 sums are exact in any order and A and B take the same bytes a lane, so every answer is the dot tile's bytes; the
 *   float steps after the sums are nn's, the narrow tile's. */
#define AMD_ROCM_BASE__ZZPRIVATE_I8W_TP  128u     /* the wide tile's pairs */
#define AMD_ROCM_BASE__ZZPRIVATE_I8W_KT  128u     /* …and the columns a slice where a CU's shared memory holds two such blocks */
#define AMD_ROCM_BASE__ZZPRIVATE_I8W_KS  64u      /* …and where it holds 64 KB (gfx90a, gfx942: ▶ `int8_launch`) */
template <uint32_t D, uint32_t MB, uint32_t KT>
static __device__ __forceinline__ void amd_rocm_base__zzprivate_int8_wide(const amd_rocm_base__int8_job* jp) {
#if AMD_ROCM_BASE__ZZPRIVATE_I8_MFMA
    const amd_rocm_base__int8_job& j = *jp;
    const uint32_t TR = 64u * MB, TP = AMD_ROCM_BASE__ZZPRIVATE_I8W_TP, KW = KT / 4u, SW = KW + 4u;
    __shared__ uint32_t ws[64u * MB * (KT / 4u + 4u)];
    __shared__ uint32_t xs[AMD_ROCM_BASE__ZZPRIVATE_I8W_TP * (KT / 4u + 4u)];
    __shared__ uint64_t pair_at[AMD_ROCM_BASE__ZZPRIVATE_I8W_TP];          /* the tile's pairs' places, scales and weights, once a tile */
    __shared__ float pair_scale[AMD_ROCM_BASE__ZZPRIVATE_I8W_TP], pair_weight[AMD_ROCM_BASE__ZZPRIVATE_I8W_TP];
    typedef int amd_rocm_base__int8_wide_sums __attribute__((ext_vector_type(16)));
#if defined(__gfx950__)
    const uint32_t LW = 4u;                          /* the words of a row a lane gives one instruction */
#elif defined(__gfx942__)
    const uint32_t LW = 2u;
#else
    const uint32_t LW = 1u;
#endif
    const uint32_t t = (uint32_t)nn__silicon__lane(), w = t / 64u, l = t % 64u, li = l % 32u, lk = l / 32u;
    const uint32_t wr = w / 2u, wc = w % 2u;           /* the wave's rows `32 · MB · wr ..`, its pairs `64 · wc ..` */
    uint32_t lev[4] = { 0u, 0u, 0u, 0u };
    if (D == 4u) amd_rocm_base__zzpackage_levels_int8(lev);
    const uint64_t cols = j.cols, slices = cols / KT;
    /* the staging's loads a lane, 16 bytes each: `x` 128 pairs × KT bytes (XC a pair's); the matrix TR rows × KT bytes at 8 bits or
     *   × KT / 2 bytes of codes at 4 bits (WC a row's) */
    const uint32_t XC = KT / 16u, XU = TP * XC / 256u, WC = D == 8u ? KT / 16u : KT / 32u, WU = TR * WC / 256u;
    for (uint64_t bp = nn__silicon__block(); bp < j.first[j.count] * j.splits; bp += nn__silicon__blocks()) {
        const uint64_t b = bp / j.splits, part = bp % j.splits;      /* the tile, and the part of its slices */
        uint64_t i = 0u;
        while (b >= j.first[i + 1u]) ++i;
        const uint64_t tiles_p = (j.pairs[i] + TP - 1u) / TP, local = b - j.first[i];
        const uint64_t r0 = (local / tiles_p) * TR, p0 = (local % tiles_p) * TP;
        const uint64_t out_rows = j.out_rows[i], pairs = j.pairs[i], pair_base = j.pairs_at[i];
        const uint8_t* codes = (const uint8_t*)(uintptr_t)j.codes[i];
        const uint64_t row_bytes = D == 8u ? cols : cols / 2u;
        amd_rocm_base__int8_wide_sums mf[MB][2];
#pragma unroll
        for (uint32_t a = 0u; a < MB; ++a)
#pragma unroll
            for (uint32_t c = 0u; c < 2u; ++c)
#pragma unroll
                for (uint32_t e = 0u; e < 16u; ++e) mf[a][c][e] = 0;
        uint4 xr[XU], wv[WU];
        auto fetch = [&](uint64_t k0) {
#pragma unroll
            for (uint32_t h = 0u; h < XU; ++h) {
                const uint32_t e = t + 256u * h, p = e / XC, c = e % XC;
                xr[h] = p0 + p < pairs ? *(const uint4*)(const void*)(j.q + (pair_base + p0 + p) * (cols / 4u) + k0 / 4u + 4u * c) : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (uint32_t h = 0u; h < WU; ++h) {
                const uint32_t e = t + 256u * h, r = e / WC, c = e % WC;
                wv[h] = r0 + r < out_rows ? *(const uint4*)(const void*)(codes + (r0 + r) * row_bytes + (D == 8u ? k0 : k0 / 2u) + 16u * c)
                                          : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store = [&]() {
#pragma unroll
            for (uint32_t h = 0u; h < XU; ++h) {
                const uint32_t e = t + 256u * h, p = e / XC, c = e % XC;
                *(uint4*)(void*)(xs + p * SW + 4u * c) = xr[h];
            }
#pragma unroll
            for (uint32_t h = 0u; h < WU; ++h) {
                const uint32_t e = t + 256u * h, r = e / WC, c = e % WC;
                if (D == 8u) *(uint4*)(void*)(ws + r * SW + 4u * c) = wv[h];
                else {
                    const uint32_t c4[4] = { wv[h].x, wv[h].y, wv[h].z, wv[h].w };
                    uint32_t* wd = ws + r * SW + 8u * c;
#pragma unroll
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        wd[2u * q] = amd_rocm_base__zzpackage_levels4(lev, c4[q] & 0xFFFFu);
                        wd[2u * q + 1u] = amd_rocm_base__zzpackage_levels4(lev, c4[q] >> 16);
                    }
                }
            }
        };
        const uint64_t low = part * slices / j.splits, high = (part + 1u) * slices / j.splits, mine = high - low;
        const uint64_t start = low + (b * 7u) % mine;
        fetch(start * KT);
        for (uint64_t s = 0u; s < mine; ++s) {
            __syncthreads();                                 /* a staging wait: the slice before read by every lane */
            store();
            __syncthreads();                                 /* a staging wait: this slice written by every lane */
            if (s + 1u < mine) { uint64_t next = start + s + 1u; if (next >= high) next -= mine; fetch(next * KT); }
#pragma unroll
            for (uint32_t k = 0u; k < KW; k += 2u * LW) {
                const uint32_t kl = k + lk * LW;
                const uint32_t* xa[2] = { xs + (64u * wc + li) * SW + kl, xs + (64u * wc + 32u + li) * SW + kl };
#pragma unroll
                for (uint32_t a = 0u; a < MB; ++a) {
                    const uint32_t* wa = ws + (32u * MB * wr + 32u * a + li) * SW + kl;
#pragma unroll
                    for (uint32_t c = 0u; c < 2u; ++c) {
#if defined(__gfx950__)
                        const uint4 av = *(const uint4*)(const void*)wa, bv = *(const uint4*)(const void*)xa[c];
                        const amd_rocm_base__int8_matrix_sums A = { (int)av.x, (int)av.y, (int)av.z, (int)av.w }, B = { (int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w };
                        mf[a][c] = __builtin_amdgcn_mfma_i32_32x32x32_i8(B, A, mf[a][c], 0, 0, 0);
#elif defined(__gfx942__)
                        const uint2 av = *(const uint2*)(const void*)wa, bv = *(const uint2*)(const void*)xa[c];
                        mf[a][c] = __builtin_amdgcn_mfma_i32_32x32x16_i8((long)((uint64_t)bv.x | ((uint64_t)bv.y << 32)),
                                                                         (long)((uint64_t)av.x | ((uint64_t)av.y << 32)), mf[a][c], 0, 0, 0);
#else
                        mf[a][c] = __builtin_amdgcn_mfma_i32_32x32x8i8((int)xa[c][0], (int)wa[0], mf[a][c], 0, 0, 0);
#endif
                    }
                }
            }
        }
        if (j.splits > 1u) {   /* a part's sums onto the tile's (▶ `int8_finish`) */
#pragma unroll
            for (uint32_t a = 0u; a < MB; ++a) {
                const uint64_t row = r0 + 32u * MB * wr + 32u * a + li;
                if (row >= out_rows) continue;
#pragma unroll
                for (uint32_t c = 0u; c < 2u; ++c)
#pragma unroll
                    for (uint32_t e = 0u; e < 16u; ++e) {
                        const uint32_t q = 64u * wc + 32u * c + 8u * (e / 4u) + 4u * lk + e % 4u;
                        if (p0 + q < pairs) atomicAdd(j.sums + j.sums_at[i] + (p0 + q) * out_rows + row, mf[a][c][e]);
                    }
            }
            continue;
        }
        /* nn's float steps, the narrow tile's: `s_b` a row, `s_a` a pair, `(s_b · s_a) · sum`, then the half or the running sum. The
         *   pairs are the instruction's A and the rows its B, so a lane holds one matrix row (`l % 32` of the block) for every pair
         *   and the 32 lanes of a register write one pair's 32 rows side by side; each pair's place, `s_a` and weight are read once a
         *   tile into shared memory. */
        if (t < TP) {
            const uint64_t p = p0 + t, pair = pair_base + (p < pairs ? p : 0u);
            pair_at[t] = j.out_at[i] + (uint64_t)j.rows[2u * pair + 1u] * j.stride[i];
            pair_scale[t] = nn_base__matrix__fast_int8_scale(j.largest[pair]);
            pair_weight[t] = j.acc ? nn__silicon__half_to_float(j.w[j.rows[2u * pair]]) : 0.0f;
        }
        __syncthreads();                                     /* a staging wait: the tile's pairs written by their lanes */
        const uint8_t* lut = (const uint8_t*)(uintptr_t)j.luts[i];
#pragma unroll
        for (uint32_t a = 0u; a < MB; ++a) {
            const uint64_t row = r0 + 32u * MB * wr + 32u * a + li;
            if (row >= out_rows) continue;
            const float row_scale = nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)lut[row * 2u] | ((uint32_t)lut[row * 2u + 1u] << 8)));
#pragma unroll
            for (uint32_t c = 0u; c < 2u; ++c)
#pragma unroll
                for (uint32_t e = 0u; e < 16u; ++e) {
                    const uint32_t q = 64u * wc + 32u * c + 8u * (e / 4u) + 4u * lk + e % 4u;
                    if (p0 + q >= pairs) continue;
                    const uint64_t at = pair_at[q];
                    const float answer = nn_base__matrix__fast_int8_answer(mf[a][c][e], row_scale, pair_scale[q]);
                    if (j.acc) j.acc[at + row] = nn_base__float__add(j.acc[at + row], nn_base__float__multiply(answer, pair_weight[q]));
                    else j.out[at + row] = amd_rocm_base__zzpackage_to_half(answer, j.over);
                }
        }
    }
#else
    (void)jp;
#endif
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_int8_wide8_128(amd_rocm_base__int8_job j) {
    amd_rocm_base__zzprivate_int8_wide<8u, 2u, AMD_ROCM_BASE__ZZPRIVATE_I8W_KT>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_int8_wide4_128(amd_rocm_base__int8_job j) {
    amd_rocm_base__zzprivate_int8_wide<4u, 2u, AMD_ROCM_BASE__ZZPRIVATE_I8W_KT>(&j);
}
/* ⭐ TWO BLOCKS A CU WHERE THE CU HAS 64 KB OF SHARED MEMORY (gfx90a, gfx942): the wide tile on slices of 64 columns, its shared
 *   memory ~21 KB, its registers held to 256 a lane, so two blocks — two waves a SIMD — share a CU. On slices of 128 a block's
 *   ~38 KB left one block a CU, and its 264 registers (68 VGPRs and 196 AGPRs) one wave a SIMD: `MEASURED` the MI300X (gfx942,
 *   rocprofv3's counters on DeepSeek's wo_b at 2,048 pairs, measurements/2026-12-23_cdna_tiles_mi300x.md): occupancy 8 %, the
 *   matrix cores busy 21 %, the bytes fetched 0.8 GB in 431 us — 1.9 TB/s of the card's 5.3 — so latency, not the bytes, bound it. */
static __global__ AMD_ROCM_BASE__ZZPACKAGE_TWO_WAVES void amd_rocm_base__zzprivate_int8_wide8_64(amd_rocm_base__int8_job j) {
    amd_rocm_base__zzprivate_int8_wide<8u, 2u, AMD_ROCM_BASE__ZZPRIVATE_I8W_KS>(&j);
}
static __global__ AMD_ROCM_BASE__ZZPACKAGE_TWO_WAVES void amd_rocm_base__zzprivate_int8_wide4_64(amd_rocm_base__int8_job j) {
    amd_rocm_base__zzprivate_int8_wide<4u, 2u, AMD_ROCM_BASE__ZZPRIVATE_I8W_KS>(&j);
}
/* The pairs `rows[0 … total)` quantised into the thread's room, their words and their largest; false where it cannot be had. */
static inline bool amd_rocm_base__zzprivate_int8_pairs(const uint16_t* values, const uint32_t* rows, uint64_t total, uint64_t columns,
                                                       const uint32_t** q, const uint32_t** largest) {
    const uint64_t q_bytes = total * columns;
    uint8_t* room = amd_rocm_base__zzprivate_int8_room(q_bytes + total * 4u + 64u);
    if (room == 0) return false;
    uint32_t* qw = (uint32_t*)(void*)room;
    uint32_t* lw = (uint32_t*)(void*)(room + q_bytes);
    void* args[] = { &qw, &lw, (void*)&values, (void*)&rows, &total, &columns };
    nn__silicon__launch((const void*)amd_rocm_base__zzprivate_int8_quantise, "amd_rocm_base__zzprivate_int8_quantise",
                        total < NN__KERNELS__BLOCKS_MAX ? (uint32_t)total : NN__KERNELS__BLOCKS_MAX, 256u, args, 0, 6u);
    *q = qw; *largest = lw;
    return true;
}
/* Whether a matrix at width `d` fits the tile: 4 or 8 bits, whole slices of 64 columns, its codes on 16 bytes (on 4 at 8 bits:
 *   their staged copy is the card's own allocation), the rows `x` names on 4 bytes. */
static inline bool amd_rocm_base__zzprivate_int8_fits(uint64_t d, uint64_t columns, const void* codes, const void* values) {
    return (d == 4u || d == 8u) && columns != 0u && columns % AMD_ROCM_BASE__ZZPRIVATE_I8_KT == 0u
        && ((uint64_t)(uintptr_t)codes) % (d == 8u ? 4u : 16u) == 0u && ((uint64_t)(uintptr_t)values) % 4u == 0u;
}
/* ⭐ A TILE'S SLICES IN PARTS, WHERE THE TILES ARE FEWER THAN THE CARD HOLDS (NN-321): each part of a tile sums its own run of
 *   slices and adds its int32 sums into `sums` (atomically: integer additions, the same total in any order), and this kernel then
 *   takes each answer through the tile's own float steps — so every answer is the one-part tile's bytes. A lane an answer. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_int8_finish(amd_rocm_base__int8_job j) {
    const uint64_t total = j.sums_at[j.count];
    for (uint64_t e = (uint64_t)nn__silicon__block() * nn__silicon__lanes() + nn__silicon__lane(); e < total;
         e += (uint64_t)nn__silicon__blocks() * nn__silicon__lanes()) {
        uint64_t i = 0u;
        while (e >= j.sums_at[i + 1u]) ++i;
        const uint64_t local = e - j.sums_at[i], p = local / j.out_rows[i], row = local - p * j.out_rows[i], pair = j.pairs_at[i] + p;
        const uint8_t* lut = (const uint8_t*)(uintptr_t)j.luts[i];
        const float row_scale = nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)lut[row * 2u] | ((uint32_t)lut[row * 2u + 1u] << 8)));
        const float answer = nn_base__matrix__fast_int8_answer(j.sums[e], row_scale, nn_base__matrix__fast_int8_scale(j.largest[pair]));
        const uint64_t at = j.out_at[i] + (uint64_t)j.rows[2u * pair + 1u] * j.stride[i] + row;
        if (j.acc) j.acc[at] = nn_base__float__add(j.acc[at], nn_base__float__multiply(answer, nn__silicon__half_to_float(j.w[j.rows[2u * pair]])));
        else j.out[at] = amd_rocm_base__zzpackage_to_half(answer, j.over);
    }
}
/* The parts' int32 sums: a buffer a thread, grown as calls ask, as the pairs' room is. */
static inline int32_t* amd_rocm_base__zzprivate_int8_sums_room(uint64_t bytes) {
    static thread_local uint8_t* room = 0;
    static thread_local uint64_t held = 0u;
    static thread_local int on = -1;
    int device = -1;
    (void)hipGetDevice(&device);
    if (room != 0 && (held < bytes || on != device)) {
        if (on == device) (void)hipFree(room);
        room = 0; held = 0u;
    }
    if (room == 0) {
        const uint64_t want = bytes < (1ull << 20) ? (1ull << 20) : bytes + bytes / 4u;
        void* made = 0;
        if (hipMalloc(&made, want) != hipSuccess) return 0;
        room = (uint8_t*)made; held = want; on = device;
    }
    return (int32_t*)(void*)room;
}
/* One job launched: its groups' tiles counted, at one width. On a card with the 32 × 32 integer MFMA, where the columns are whole
 *   slices and every matrix meets more than 64 pairs, the wide tile (128 rows by 128 pairs); otherwise the narrow tile. `MEASURED`
 *   the MI350X (`peak_c7_*`): the wide tile 1.0 – 1.6 times the narrow one's rate on every shape of the GEMM timer.
 *   ⭐ THE WIDE TILE'S SLICE, WHERE THE CU HAS 64 KB OF SHARED MEMORY: 64 columns (two blocks a CU) or 128 (one block a CU, half
 *   the staging waits), as kernels.cuh's `rounds_halved` picks them from the tiles.
 *   ⭐ PARTS: on such a card, where the tiles are half the CUs or fewer, each tile's slices are cut into as many parts as there are
 *   CUs a tile — a part at least four slices — the parts' sums added by `int8_finish`. `MEASURED` the MI300X (the GEMM timer and
 *   its PEAK_SMALL, measurements/2026-12-23_cdna_tiles_mi300x.md): faster wherever a tile has two CUs or more; with a tile a CU or
 *   more, two parts slower, the CUs already busy and the parts' sums their own traffic. */
static inline void amd_rocm_base__zzprivate_int8_launch(amd_rocm_base__int8_job* j, uint32_t d) {
    bool small = false;
    const bool matrix_card = amd_rocm_base__zzpackage_matrix_card(&small);
    bool wide = j->cols % (small ? AMD_ROCM_BASE__ZZPRIVATE_I8W_KS : AMD_ROCM_BASE__ZZPRIVATE_I8W_KT) == 0u && matrix_card;
    for (uint64_t i = 0u; wide && i < j->count; ++i) wide = j->pairs[i] > 64u;
    const uint32_t tr = wide ? 128u : AMD_ROCM_BASE__ZZPRIVATE_I8_TR, tp = wide ? AMD_ROCM_BASE__ZZPRIVATE_I8W_TP : AMD_ROCM_BASE__ZZPRIVATE_I8_TP;
    j->first[0] = 0u; j->sums_at[0] = 0u;
    for (uint64_t i = 0u; i < j->count; ++i) {
        j->first[i + 1u] = j->first[i] + ((j->out_rows[i] + tr - 1u) / tr) * ((j->pairs[i] + tp - 1u) / tp);
        j->sums_at[i + 1u] = j->sums_at[i] + j->pairs[i] * j->out_rows[i];
    }
    const uint64_t tiles = j->first[j->count];
    if (tiles == 0u) return;
    const void* halved_kernel = d == 8u ? (const void*)amd_rocm_base__zzprivate_int8_wide8_64 : (const void*)amd_rocm_base__zzprivate_int8_wide4_64;
    const void* whole_kernel = d == 8u ? (const void*)amd_rocm_base__zzprivate_int8_wide8_128 : (const void*)amd_rocm_base__zzprivate_int8_wide4_128;
    bool halved = small && (j->cols % AMD_ROCM_BASE__ZZPRIVATE_I8W_KT != 0u || amd_rocm_base__zzpackage_rounds_halved(tiles, halved_kernel, whole_kernel));
    bool parts = matrix_card;
    uint64_t forced = 0u;
    const uint64_t kt = wide ? (halved ? AMD_ROCM_BASE__ZZPRIVATE_I8W_KS : AMD_ROCM_BASE__ZZPRIVATE_I8W_KT) : AMD_ROCM_BASE__ZZPRIVATE_I8_KT;
    const void* kernel = wide && halved ? (d == 8u ? (const void*)amd_rocm_base__zzprivate_int8_wide8_64 : (const void*)amd_rocm_base__zzprivate_int8_wide4_64)
                       : wide ? (d == 8u ? (const void*)amd_rocm_base__zzprivate_int8_wide8_128 : (const void*)amd_rocm_base__zzprivate_int8_wide4_128)
                              : (d == 8u ? (const void*)amd_rocm_base__zzprivate_int8_tile8 : (const void*)amd_rocm_base__zzprivate_int8_tile4);
    const char* name = wide && halved ? (d == 8u ? "amd_rocm_base__zzprivate_int8_wide8_64" : "amd_rocm_base__zzprivate_int8_wide4_64")
                     : wide ? (d == 8u ? "amd_rocm_base__zzprivate_int8_wide8_128" : "amd_rocm_base__zzprivate_int8_wide4_128")
                            : (d == 8u ? "amd_rocm_base__zzprivate_int8_tile8" : "amd_rocm_base__zzprivate_int8_tile4");
    j->splits = 1u; j->sums = 0;
    if (parts) {
        const uint64_t most = (j->cols / kt) / 4u;
        uint64_t want = (uint64_t)amd_rocm_base__zzpackage_compute_units() / tiles;
        if (want < 2u) want = 1u;
        if (forced) want = forced;
        if (want > most) want = most;
        if (want > 1u) {
            int32_t* sums = amd_rocm_base__zzprivate_int8_sums_room(j->sums_at[j->count] * 4u);
            if (sums != 0 && hipMemsetAsync(sums, 0, j->sums_at[j->count] * 4u, 0) == hipSuccess) { j->splits = want; j->sums = sums; }
        }
    }
    const uint64_t launched = tiles * j->splits;
    const uint32_t blocks = launched < NN__KERNELS__BLOCKS_MAX ? (uint32_t)launched : NN__KERNELS__BLOCKS_MAX;
    void* args[] = { j };
    nn__silicon__launch(kernel, name, blocks, 256u, args, 0, 1u);
    if (j->splits > 1u) {
        const uint64_t want = (j->sums_at[j->count] + 255u) / 256u;
        nn__silicon__launch((const void*)amd_rocm_base__zzprivate_int8_finish, "amd_rocm_base__zzprivate_int8_finish",
                            want < NN__KERNELS__BLOCKS_MAX ? (uint32_t)want : NN__KERNELS__BLOCKS_MAX, 256u, args, 0, 1u);
    }
}
/* A call over `count` matrices (a single matrix is a list of one): each checked, its rows the room holds, its tq8 levels staged;
 *   the pairs quantised once, then a launch a width. False, and nothing launched, where one does not fit. `sum` the downs' form:
 *   their matrices launched one after another, so a row's additions land in the matrices' order. */
static inline bool amd_rocm_base__zzpackage_int8_gemm(uint16_t* out, float* acc, const nn__expert_groups* g, const uint16_t* values, const uint32_t* rows,
                                                      const uint16_t* weight, uint64_t columns, uint64_t out_stride, unsigned int* overflowed) {
    if (g->count == 0u || g->count > NN__EXPERT_GROUPS__MAX) return false;
    amd_rocm_base__int8_job jobs[2] = {};
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < g->count; ++i) {
        if (!amd_rocm_base__zzprivate_int8_fits(g->d[i], columns, (const void*)(uintptr_t)g->codes[i], values)) {
            amd_rocm_base__zzpackage_arm_say("fastGEMMint8", "the fit", g->d[i], columns, (const void*)(uintptr_t)g->codes[i], values);
            return false;
        }
        if (g->pairs_at[i] + g->pairs[i] > total) total = g->pairs_at[i] + g->pairs[i];
    }
    if (total == 0u) return true;
    uint64_t staged[NN__EXPERT_GROUPS__MAX];
    for (uint64_t i = 0u; i < g->count; ++i) {
        staged[i] = g->codes[i];
        if (g->d[i] == 8u && g->out_rows[i] != 0u) {
            const uint8_t* levels = amd_rocm_base__zzprivate_int8_levels((const uint8_t*)(uintptr_t)g->codes[i], g->out_rows[i], columns);
            if (levels == 0) {
                amd_rocm_base__zzpackage_arm_say("fastGEMMint8", "no room for the staged levels", 8u, columns, (const void*)(uintptr_t)g->codes[i], values);
                return false;
            }
            staged[i] = (uint64_t)(uintptr_t)levels;
        }
    }
    const uint32_t* q = 0;
    const uint32_t* largest = 0;
    if (!amd_rocm_base__zzprivate_int8_pairs(values, rows, total, columns, &q, &largest)) return false;
    for (uint32_t k = 0u; k < 2u; ++k) {
        amd_rocm_base__int8_job* j = &jobs[k];
        j->cols = columns; j->out = out; j->acc = acc; j->q = q; j->largest = largest; j->rows = rows; j->w = weight; j->over = overflowed;
    }
    for (uint64_t i = 0u; i < g->count; ++i) {
        if (g->out_rows[i] == 0u || g->pairs[i] == 0u) continue;
        amd_rocm_base__int8_job* j = &jobs[g->d[i] == 8u ? 0u : 1u];
        const uint64_t n = j->count;
        j->codes[n] = staged[i]; j->luts[n] = g->luts[i]; j->out_rows[n] = g->out_rows[i]; j->out_at[n] = g->out_at[i];
        j->pairs_at[n] = g->pairs_at[i]; j->pairs[n] = g->pairs[i]; j->stride[n] = out_stride != 0u ? out_stride : g->out_rows[i]; j->count = n + 1u;
        if (acc) {                                           /* the downs: this matrix now, alone */
            amd_rocm_base__zzprivate_int8_launch(j, (uint32_t)g->d[i]);
            j->count = 0u;
        }
    }
    if (!acc) {
        if (jobs[0].count) amd_rocm_base__zzprivate_int8_launch(&jobs[0], 8u);
        if (jobs[1].count) amd_rocm_base__zzprivate_int8_launch(&jobs[1], 4u);
    }
    return true;
}
/* One matrix's call — nn's door's operands — as a list of one; the rows the codes and scales hold. */
static inline bool amd_rocm_base__zzprivate_int8_one(uint16_t* out, float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                     uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                     uint64_t count, uint64_t d, uint64_t out_rows, uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = columns * d / 8u;
    if (row_bytes == 0u) return false;
    const uint64_t held_codes = weights_room / row_bytes, held_scales = scales_room / 2u, held = held_codes < held_scales ? held_codes : held_scales;
    nn__expert_groups g = {};
    g.codes[0] = (uint64_t)(uintptr_t)weights; g.luts[0] = (uint64_t)(uintptr_t)scales; g.out_rows[0] = out_rows < held ? out_rows : held;
    g.d[0] = d; g.out_at[0] = 0u; g.pairs_at[0] = 0u; g.pairs[0] = count; g.count = 1u;
    if (g.out_rows[0] == 0u || count == 0u) return d == 4u || d == 8u;
    return amd_rocm_base__zzpackage_int8_gemm(out, acc, &g, values, rows, weight, columns, 0u, overflowed);
}

static void nn_amd_rocm_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                                unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_int8_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 8u, out_rows, columns, overflowed))
        nn_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns,
                                                                   overflowed);
}
static void nn_amd_rocm_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                const uint32_t* rows, uint64_t count, uint64_t out_rows, uint64_t columns,
                                                                                unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_int8_one(out, 0, weights, weights_room, scales, scales_room, values, rows, 0, count, 4u, out_rows, columns, overflowed))
        nn_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, rows, count, out_rows, columns,
                                                                   overflowed);
}
static void nn_amd_rocm_base__expert__rows_sum_fast_int8_tq8(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                             uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                             uint64_t count, uint64_t out_rows, uint64_t columns) {
    if (!amd_rocm_base__zzprivate_int8_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 8u, out_rows, columns, 0))
        nn_base__expert__rows_sum_fast_int8_tq8(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}
static void nn_amd_rocm_base__expert__rows_sum_fast_int8_tq4(float* acc, const uint8_t* weights, uint64_t weights_room, const uint8_t* scales,
                                                             uint64_t scales_room, const uint16_t* values, const uint32_t* rows, const uint16_t* weight,
                                                             uint64_t count, uint64_t out_rows, uint64_t columns) {
    if (!amd_rocm_base__zzprivate_int8_one(0, acc, weights, weights_room, scales, scales_room, values, rows, weight, count, 4u, out_rows, columns, 0))
        nn_base__expert__rows_sum_fast_int8_tq4(acc, weights, weights_room, scales, scales_room, values, rows, weight, count, out_rows, columns);
}

/* ══ ⭐⭐ fastGEMVint8 — a vector at a time ══════════════════════════════════════════════════════════════════════════════
 * Every block quantises `x` into its shared memory, eight halves a lane at a time (the largest first, a wave's by shuffles and
 *   the block's through four words), then its waves take rows: a wave a row, lane `l` the row's words `l`, `l + 64`, … — at 8
 *   bits four levels a word against four of `x`'s, at 4 bits eight codes a word turned into two words of levels — four of
 *   them loaded before their sums, two rows at a time; the wave's 64 integers added by shuffles. The answer is nn's float
 *   steps on the wave's first lane. The forms are nn's three: a row of the groups into `out + out_at[i]`; or every group's
 *   row `r` in the groups' order, `fma(answer_i, w[out_at[i]], ·)` from +0, then the residual. */
typedef struct amd_rocm_base__int8_gemv_job {
    nn__matrix_groups g;                  /* tq8 groups' codes replaced by their staged levels */
    uint16_t* out; const uint16_t* x; const uint16_t* weight; const uint16_t* residual;
    uint64_t rows, columns, total, sum; unsigned int* over;
} amd_rocm_base__int8_gemv_job;
/* Row `r` of a matrix at width `D` (its words at `row`, `words` of them) against the block's `x`: the wave's integer, on every
 *   lane. The offsets in 32 bits: a row's words, and `x`'s, are under 2^13 (`…_I8_KEEP` columns). */
template <uint32_t D>
static __device__ inline int32_t amd_rocm_base__zzprivate_int8_row(const uint32_t* row, uint32_t words, const uint32_t* qs, const uint32_t* lev, uint32_t lane) {
    int32_t s = 0;
    for (uint32_t w0 = 0u; w0 < words; w0 += 4u * AMD_ROCM_BASE__ZZPRIVATE_WAVE) {
        uint32_t v[4];
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) { const uint32_t w = w0 + u * AMD_ROCM_BASE__ZZPRIVATE_WAVE + lane; v[u] = w < words ? row[w] : 0u; }
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            const uint32_t w = w0 + u * AMD_ROCM_BASE__ZZPRIVATE_WAVE + lane;
            if (w >= words) continue;
            if (D == 8u) s = amd_rocm_base__zzpackage_dot4(v[u], qs[w], s);
            else {
                const uint2 q = *(const uint2*)(const void*)(qs + 2u * w);
                s = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzpackage_levels4(lev, v[u] & 0xFFFFu), q.x, s);
                s = amd_rocm_base__zzpackage_dot4(amd_rocm_base__zzpackage_levels4(lev, v[u] >> 16), q.y, s);
            }
        }
    }
    for (uint32_t o = AMD_ROCM_BASE__ZZPRIVATE_WAVE / 2u; o > 0u; o >>= 1) s += (int32_t)AMD_ROCM_BASE__ZZPACKAGE_SHFL_XOR((int)s, (int)o);
    return s;
}
/* …of group `i`'s matrix, at its width. */
static __device__ inline int32_t amd_rocm_base__zzprivate_int8_group_row(const amd_rocm_base__int8_gemv_job& j, uint64_t i, uint64_t r, const uint32_t* qs,
                                                                         const uint32_t* lev, uint32_t lane) {
    const uint32_t words = (uint32_t)(j.g.d[i] == 8u ? j.columns / 4u : j.columns / 8u);
    const uint32_t* row = (const uint32_t*)(uintptr_t)j.g.codes[i] + r * words;
    return j.g.d[i] == 8u ? amd_rocm_base__zzprivate_int8_row<8u>(row, words, qs, lev, lane) : amd_rocm_base__zzprivate_int8_row<4u>(row, words, qs, lev, lane);
}
/* ⭐ THE SUM FORM OVER SEVERAL GROUPS (NN-322): nn's sum takes group `i` against its own vector `x + i · columns`, quantised by its
 *   own largest, so every block quantises each group's vector into its own place in shared memory (`groups · columns` bytes) and
 *   keeps each group's `s_a`; one group, and the grouped form, quantise the one `x`. */
static __global__ AMD_ROCM_BASE__ZZPRIVATE_BOUNDS void amd_rocm_base__zzprivate_int8_gemv(amd_rocm_base__int8_gemv_job j) {
    extern __shared__ uint32_t qs[];
    __shared__ uint32_t parts[16];
    /* each group's `s_a` in shared memory, as every lane reads it by the group's number (a lane's own array so read would live
     *   in its scratch memory) */
    __shared__ float vector_scales[NN__MATRIX_GROUPS__MAX];
    const uint64_t groups = j.sum ? j.g.count : 1u;
    const uint32_t most = amd_rocm_base__zzprivate_int8_largest(j.x, j.columns, parts);
    amd_rocm_base__zzprivate_int8_write(qs, j.x, j.columns, nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(most)));
    const float vector_scale = nn_base__matrix__fast_int8_scale(most);
    if (nn__silicon__lane() == 0u) vector_scales[0] = vector_scale;
    for (uint64_t i = 1u; i < groups && i < NN__MATRIX_GROUPS__MAX; ++i) {     /* the sum form's other groups */
        const uint16_t* xi = j.x + i * j.columns;
        const uint32_t most_i = amd_rocm_base__zzprivate_int8_largest(xi, j.columns, parts);
        amd_rocm_base__zzprivate_int8_write(qs + i * (j.columns / 4u), xi, j.columns,
                                            nn_base__expert__int8_vector_inverse(nn_base__expert__int8_vector_largest(most_i)));
        if (nn__silicon__lane() == 0u) vector_scales[i] = nn_base__matrix__fast_int8_scale(most_i);
    }
    __syncthreads();                                         /* a staging wait: every group's `x` and `s_a` written by its lanes */
    uint32_t lev[4];
    amd_rocm_base__zzpackage_levels_int8(lev);
    const uint32_t lane = (uint32_t)(nn__silicon__lane() % AMD_ROCM_BASE__ZZPRIVATE_WAVE);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(nn__silicon__lane() / AMD_ROCM_BASE__ZZPRIVATE_WAVE));
    const uint64_t waves = (uint64_t)nn__silicon__blocks() * AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    for (uint64_t t = (uint64_t)nn__silicon__block() * AMD_ROCM_BASE__ZZPRIVATE_ROWS + wave; t < j.total; t += waves) {
        if (j.sum) {
            float sum = 0.0f;
            for (uint64_t i = 0u; i < j.g.count; ++i) {
                const int32_t s = amd_rocm_base__zzprivate_int8_group_row(j, i, t, qs + i * (j.columns / 4u), lev, lane);
                const uint8_t* lut = (const uint8_t*)(uintptr_t)j.g.luts[i];
                const float answer = nn_base__matrix__fast_int8_answer(
                    s, nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)lut[t * 2u] | ((uint32_t)lut[t * 2u + 1u] << 8))), vector_scales[i]);
                sum = nn_base__float__multiply_add(answer, nn__silicon__half_to_float(j.weight[j.g.out_at[i]]), sum);
            }
            if (lane == 0u)
                j.out[t] = amd_rocm_base__zzpackage_to_half(nn_base__float__add(nn__silicon__half_to_float(j.residual[t]), sum), j.over);
        } else {
            uint64_t i = 0u, r = t;
            while (r >= j.g.rows[i]) { r -= j.g.rows[i]; ++i; }
            const int32_t s = amd_rocm_base__zzprivate_int8_group_row(j, i, r, qs, lev, lane);
            if (lane == 0u) {
                const uint8_t* lut = (const uint8_t*)(uintptr_t)j.g.luts[i];
                const float answer = nn_base__matrix__fast_int8_answer(
                    s, nn_base__matrix__fast_int8_row_scale((uint16_t)((uint32_t)lut[r * 2u] | ((uint32_t)lut[r * 2u + 1u] << 8))), vector_scale);
                j.out[j.g.out_at[i] + r] = amd_rocm_base__zzpackage_to_half(answer, j.over);
            }
        }
    }
}
/* A GEMV call: every group 4 or 8 bits, whole words of codes a row (32 columns), `x` held in a block's shared memory; tq8 groups
 *   staged. False, and nothing launched, where it does not fit. `rows` the sum form's rows; 0 the grouped form. */
static inline bool amd_rocm_base__zzprivate_int8_gemv_launch(uint16_t* out, const nn__matrix_groups* gate, const uint16_t* values, const uint16_t* weight,
                                                             const uint16_t* residual, uint64_t rows, uint64_t columns, bool sum,
                                                             unsigned int* overflowed) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX || columns == 0u || columns % 32u != 0u
     || (sum ? gate->count : 1u) * columns > AMD_ROCM_BASE__ZZPRIVATE_I8_KEEP || ((uint64_t)(uintptr_t)values) % 4u != 0u) {
        amd_rocm_base__zzpackage_arm_say("fastGEMVint8", "the fit", gate->count ? gate->d[0] : 0u, columns, 0, values);
        return false;
    }
    amd_rocm_base__int8_gemv_job j = {};
    j.g = *gate;
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < gate->count; ++i) {
        if ((gate->d[i] != 4u && gate->d[i] != 8u) || gate->codes[i] % 4u != 0u) {
            amd_rocm_base__zzpackage_arm_say("fastGEMVint8", "a group's width or codes", gate->d[i], columns, (const void*)(uintptr_t)gate->codes[i], values);
            return false;
        }
        const uint64_t n = sum ? rows : gate->rows[i];
        total += n;
        if (gate->d[i] == 8u && n != 0u) {
            const uint8_t* levels = amd_rocm_base__zzprivate_int8_levels((const uint8_t*)(uintptr_t)gate->codes[i], n, columns);
            if (levels == 0) {
                amd_rocm_base__zzpackage_arm_say("fastGEMVint8", "no room for the staged levels", 8u, columns, (const void*)(uintptr_t)gate->codes[i], values);
                return false;
            }
            j.g.codes[i] = (uint64_t)(uintptr_t)levels;
        }
    }
    j.total = sum ? rows : total;
    if (j.total == 0u) return true;
    j.out = out; j.x = values; j.weight = weight; j.residual = residual; j.rows = rows; j.columns = columns; j.sum = sum ? 1u : 0u; j.over = overflowed;
    const size_t room = (size_t)((sum ? gate->count : 1u) * columns);   /* each group's `x` in the sum form, the one `x` otherwise */
    const uint64_t want = (j.total + AMD_ROCM_BASE__ZZPRIVATE_ROWS - 1u) / AMD_ROCM_BASE__ZZPRIVATE_ROWS;
    const uint32_t most = 4u * amd_rocm_base__zzpackage_compute_units();     /* the prototype's best on the 4B's shapes */
    const uint32_t blocks = want < most ? (uint32_t)want : most;
    void* args[] = { &j };
    const hipError_t e = hipLaunchKernel((const void*)amd_rocm_base__zzprivate_int8_gemv, dim3(blocks), dim3(AMD_ROCM_BASE__ZZPRIVATE_ROWS * AMD_ROCM_BASE__ZZPRIVATE_WAVE),
                                         args, room, 0);
    amd_rocm_base__zzpackage_queued = 1u;   /* the calling verb returns before the card has run it (▶ sys.cuh) */
    if (e != hipSuccess) {
        fprintf(stderr, AMD_ROCM_BASE__NAME ": amd_rocm_base__zzprivate_int8_gemv did not launch (%u blocks): %s\n", blocks, hipGetErrorString(e));
        amd_rocm_base__zzpackage_launch_refused();
    }
    return true;
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(uint16_t* out, const uint8_t* weights, uint64_t weights_room,
                                                                                      const uint8_t* scales, uint64_t scales_room, const uint16_t* values,
                                                                                      uint64_t bits, uint64_t rows, uint64_t columns, unsigned int* overflowed) {
    const uint64_t row_bytes = columns * bits / 8u, held_codes = row_bytes == 0u ? 0u : weights_room / row_bytes, held_scales = scales_room / 2u;
    const uint64_t held = held_codes < held_scales ? held_codes : held_scales;
    nn__matrix_groups one = {};
    one.codes[0] = (uint64_t)(uintptr_t)weights; one.luts[0] = (uint64_t)(uintptr_t)scales; one.rows[0] = rows < held ? rows : held; one.d[0] = bits;
    one.count = 1u;
    if (!amd_rocm_base__zzprivate_int8_gemv_launch(out, &one, values, 0, 0, 0u, columns, false, overflowed))
        nn_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16(out, weights, weights_room, scales, scales_room, values, bits, rows, columns, overflowed);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate, const uint16_t* values,
                                                                                              uint64_t columns, unsigned int* overflowed) {
    if (!amd_rocm_base__zzprivate_int8_gemv_launch(out, &gate, values, 0, 0, 0u, columns, false, overflowed))
        nn_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16(out, gate, values, columns, overflowed);
}
static void nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(uint16_t* out, nn__matrix_groups gate,
                                                                                                  const uint16_t* values, const uint16_t* weight,
                                                                                                  const uint16_t* residual, uint64_t rows, uint64_t columns,
                                                                                                  unsigned int* overflowed) {
    /* each group against its own `x` (`values + i · columns`) and its own s_a, as nn's sum takes them (▶ the kernel's head) */
    if (!amd_rocm_base__zzprivate_int8_gemv_launch(out, &gate, values, weight, residual, rows, columns, true, overflowed))
        nn_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16(out, gate, values, weight, residual, rows, columns, overflowed);
}

/* `SILVANN_AMD_FAST_INT8=1` (internal): whether the family's coded GEMMs and GEMVs at 4 and 8 bits go to fastGEMMint8 and
 *   fastGEMVint8 — a site's rows and its positions both, so its two forms are the same arithmetic — their rate and their error
 *   measured in a model; off, the doors as they ship. */
static inline bool amd_rocm_base__zzpackage_int8_arm(void) {
    static int int8 = 0;
    return int8 != 0;
}
/* Whether every group of a GEMV call is at 4 or 8 bits: what the int8 arm sends to fastGEMVint8. */
static inline bool amd_rocm_base__zzpackage_int8_widths(const nn__matrix_groups* gate) {
    if (gate->count == 0u || gate->count > NN__MATRIX_GROUPS__MAX) return false;
    for (uint64_t i = 0u; i < gate->count; ++i) if (gate->d[i] != 4u && gate->d[i] != 8u) return false;
    return true;
}


/* The identity pairs `(k, k)` for `n` inputs, on the bound card: a buffer a thread grown as calls ask. */
static inline const uint32_t* amd_rocm_base__zzpackage_int8_inputs(uint64_t n) {
    static thread_local uint32_t* pairs = 0;
    static thread_local uint64_t held = 0u;
    static thread_local int on = -1;
    int device = -1;
    (void)hipGetDevice(&device);
    if (pairs != 0 && (held < n || on != device)) {
        if (on == device) (void)hipFree(pairs);
        pairs = 0; held = 0u;
    }
    if (pairs == 0) {
        const uint64_t want = n < 4096u ? 4096u : n;
        uint32_t* host = (uint32_t*)malloc(want * 8u);
        void* made = 0;
        if (host == 0 || hipMalloc(&made, want * 8u) != hipSuccess) { free(host); return 0; }
        for (uint64_t k = 0u; k < want; ++k) { host[2u * k] = (uint32_t)k; host[2u * k + 1u] = (uint32_t)k; }
        const bool written = hipMemcpy(made, host, want * 8u, hipMemcpyHostToDevice) == hipSuccess;
        free(host);
        if (!written) { (void)hipFree(made); return 0; }
        pairs = (uint32_t*)made; held = want; on = device;
    }
    return pairs;
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_INT8_CUH */
