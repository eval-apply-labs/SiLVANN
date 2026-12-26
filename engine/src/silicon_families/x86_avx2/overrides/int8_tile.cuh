/* ══ fastGEMMint8 AND fastGEMVint8'S BODIES — ONE TEXT, BUILT AT EACH VECTOR LEVEL ═══════════════════════════════════════
 * No guard: `int8.cuh` includes this file once a level, after the call, the staging and the answers' float steps it reads,
 * and says each time how it is built —
 *   X86_AVX2__ZZPRIVATE_Q(name)          a body's name: `x86_avx2__zzprivate_<name>_<level>`
 *   X86_AVX2__ZZPRIVATE_Q_TARGET         what it is compiled for
 *   X86_AVX2__ZZPRIVATE_Q_V              the vector of bytes, and X86_AVX2__ZZPRIVATE_Q_STEP its bytes
 *   X86_AVX2__ZZPRIVATE_Q_LOAD(p)        a vector of bytes from `p`, and X86_AVX2__ZZPRIVATE_Q_STORE(p, v) one to `p`
 *   X86_AVX2__ZZPRIVATE_Q_ABS(w)         the levels' magnitudes, unsigned
 *   X86_AVX2__ZZPRIVATE_Q_SIGN(x, w)     `x` with the sign of `w` (where `w` is 0 either sign: its magnitude is 0)
 *   X86_AVX2__ZZPRIVATE_Q_SUM(a, u, s)   the 32-bit lanes of `a` with the products of `u` (unsigned) and `s` (signed), four
 *                                        bytes a lane: `maddubs` then `madd` over ones then `add`, or VNNI's `dpbusd`
 *   X86_AVX2__ZZPRIVATE_Q_ZERO()         a vector of zeros
 *   X86_AVX2__ZZPRIVATE_Q_REDUCE(a)      the sum of the 32-bit lanes
 *   X86_AVX2__ZZPRIVATE_Q_TABLE4()       nn's 4-bit int8 table, in every 128-bit lane
 *   X86_AVX2__ZZPRIVATE_Q_EXPAND4(p, t)  `X86_AVX2__ZZPRIVATE_Q_STEP` 4-bit codes from `p` as their int8 levels, by `pshufb`
 *   X86_AVX2__ZZPRIVATE_Q_LOW(c), _HIGH(c)  each byte's low and high nibble
 * ⭐ THE SAME INTEGERS AT EVERY LEVEL, `REASONED`: `u` is a level's magnitude, at most 127, and `s` an activation quantised to
 *   ±127 with the level's sign, so a pair's sum in `maddubs` is at most 2 × 127 × 127 = 32,258 and never saturates its 16
 *   bits; `madd` then adds two pairs into the lane `dpbusd` adds the same four products into, exactly. A row's integer is
 *   exact in any order (|q · level| ≤ 16,129, 133,143 columns under 2^31), so every level gives nn's body's integer, and the
 *   float steps after it are nn's own functions. */

/* `X86_AVX2__ZZPRIVATE_Q_STEP` columns of a row's levels: from the staged or expanded levels, or from the 4-bit codes */
#define X86_AVX2__ZZPRIVATE_Q_LEVELS(d, at, k, t) \
    ((d) == 8u ? X86_AVX2__ZZPRIVATE_Q_LOAD((const int8_t*)(at) + (k)) : X86_AVX2__ZZPRIVATE_Q_EXPAND4((const uint8_t*)(at) + (k) / 2u, (t)))

/* A 4-bit row's codes as its int8 levels, `columns` of them (whole steps), into `out`. */
static X86_AVX2__ZZPRIVATE_Q_TARGET void X86_AVX2__ZZPRIVATE_Q(expand4)(const uint8_t* codes, int8_t* out, uint64_t columns) {
    const X86_AVX2__ZZPRIVATE_Q_V t = X86_AVX2__ZZPRIVATE_Q_TABLE4();
    for (uint64_t k = 0u; k < columns; k += X86_AVX2__ZZPRIVATE_Q_STEP)
        X86_AVX2__ZZPRIVATE_Q_STORE(out + k, X86_AVX2__ZZPRIVATE_Q_EXPAND4(codes + k / 2u, t));
}

/* ⭐ THE GEMM'S TILE: two rows of levels against four pairs' integers, eight int32 sums held over the whole row. Each step
 *   loads the two rows' levels once and each pair's integers once, for the eight products. */
static X86_AVX2__ZZPRIVATE_Q_TARGET inline void X86_AVX2__ZZPRIVATE_Q(tile)(const int8_t* first, const int8_t* second, const int8_t* const* x,
                                                                           uint64_t columns, int32_t* sums) {
    X86_AVX2__ZZPRIVATE_Q_V a0 = X86_AVX2__ZZPRIVATE_Q_ZERO(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    const int8_t *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    for (uint64_t k = 0u; k < columns; k += X86_AVX2__ZZPRIVATE_Q_STEP) {
        const X86_AVX2__ZZPRIVATE_Q_V w0 = X86_AVX2__ZZPRIVATE_Q_LOAD(first + k), w1 = X86_AVX2__ZZPRIVATE_Q_LOAD(second + k);
        const X86_AVX2__ZZPRIVATE_Q_V u0 = X86_AVX2__ZZPRIVATE_Q_ABS(w0), u1 = X86_AVX2__ZZPRIVATE_Q_ABS(w1);
        X86_AVX2__ZZPRIVATE_Q_V v = X86_AVX2__ZZPRIVATE_Q_LOAD(x0 + k);
        a0 = X86_AVX2__ZZPRIVATE_Q_SUM(a0, u0, X86_AVX2__ZZPRIVATE_Q_SIGN(v, w0)); b0 = X86_AVX2__ZZPRIVATE_Q_SUM(b0, u1, X86_AVX2__ZZPRIVATE_Q_SIGN(v, w1));
        v = X86_AVX2__ZZPRIVATE_Q_LOAD(x1 + k);
        a1 = X86_AVX2__ZZPRIVATE_Q_SUM(a1, u0, X86_AVX2__ZZPRIVATE_Q_SIGN(v, w0)); b1 = X86_AVX2__ZZPRIVATE_Q_SUM(b1, u1, X86_AVX2__ZZPRIVATE_Q_SIGN(v, w1));
        v = X86_AVX2__ZZPRIVATE_Q_LOAD(x2 + k);
        a2 = X86_AVX2__ZZPRIVATE_Q_SUM(a2, u0, X86_AVX2__ZZPRIVATE_Q_SIGN(v, w0)); b2 = X86_AVX2__ZZPRIVATE_Q_SUM(b2, u1, X86_AVX2__ZZPRIVATE_Q_SIGN(v, w1));
        v = X86_AVX2__ZZPRIVATE_Q_LOAD(x3 + k);
        a3 = X86_AVX2__ZZPRIVATE_Q_SUM(a3, u0, X86_AVX2__ZZPRIVATE_Q_SIGN(v, w0)); b3 = X86_AVX2__ZZPRIVATE_Q_SUM(b3, u1, X86_AVX2__ZZPRIVATE_Q_SIGN(v, w1));
    }
    sums[0] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a0); sums[1] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a1);
    sums[2] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a2); sums[3] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a3);
    sums[4] = X86_AVX2__ZZPRIVATE_Q_REDUCE(b0); sums[5] = X86_AVX2__ZZPRIVATE_Q_REDUCE(b1);
    sums[6] = X86_AVX2__ZZPRIVATE_Q_REDUCE(b2); sums[7] = X86_AVX2__ZZPRIVATE_Q_REDUCE(b3);
}

/* ⭐ THE GEMM, A POOL BLOCK A RUN OF THE CALL'S ROWS (every matrix's, one after another). A chunk of a matrix's rows has its
 *   levels at hand — a tq8 matrix's staged copy, or the chunk's rows expanded once into the thread's scratch — and meets the
 *   pairs a block of them at a time, a block whose integers fit half the L2, two rows by four pairs a tile. Every answer is
 *   its row's and its pair's alone, so the blocks' shapes change no bit of it. */
static X86_AVX2__ZZPRIVATE_Q_TARGET void X86_AVX2__ZZPRIVATE_Q(gemm)(void* a) {
    const x86_avx2__tqint8_call* c = (const x86_avx2__tqint8_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks(), columns = c->cols;
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    const uint64_t chunk = x86_avx2__zzpackage_tqint8_chunk(columns), block = x86_avx2__zzpackage_tqint8_pair_block(columns);
    const X86_AVX2__ZZPRIVATE_Q_V t = X86_AVX2__ZZPRIVATE_Q_TABLE4();
    (void)t;
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; base += c->m[i].out_rows, ++i) {
        const x86_avx2__tqint8_matrix* m = &c->m[i];
        if (t1 <= base || t0 >= base + m->out_rows) continue;
        const uint64_t ra = t0 > base ? t0 - base : 0u, rb = t1 - base < m->out_rows ? t1 - base : m->out_rows;
        const uint64_t row_bytes = columns * m->d / 8u;
        for (uint64_t ch = ra; ch < rb; ch += chunk) {
            const uint64_t rows = rb - ch < chunk ? rb - ch : chunk;
            const int8_t* levels = m->levels != 0 ? m->levels + ch * columns : 0;
            if (levels == 0) {
                int8_t* room = x86_avx2__zzpackage_tqint8_scratch(rows * columns);
                if (room == 0) { x86_avx2__zzpackage_tqint8_rows_generic(c, m, ch, ch + rows); continue; }
                for (uint64_t r = 0u; r < rows; ++r) {
                    if (m->d == 4u) X86_AVX2__ZZPRIVATE_Q(expand4)(m->codes + (ch + r) * row_bytes, room + r * columns, columns);
                    else x86_avx2__zzpackage_tqint8_expand8(m->codes + (ch + r) * row_bytes, room + r * columns, columns);
                }
                levels = room;
            }
            float scale[2];
            int32_t sums[8];
            for (uint64_t pb = 0u; pb < m->pairs; pb += block) {
                const uint64_t pe = m->pairs - pb < block ? m->pairs : pb + block;
                for (uint64_t r = 0u; r < rows; r += 2u) {
                    const bool two = r + 1u < rows;
                    const int8_t* first = levels + r * columns, *second = two ? first + columns : first;
                    scale[0] = nn_base__matrix__fast_int8_row_scale(x86_avx2__zzpackage_tqint8_scale_bits(m->luts, ch + r));
                    scale[1] = two ? nn_base__matrix__fast_int8_row_scale(x86_avx2__zzpackage_tqint8_scale_bits(m->luts, ch + r + 1u)) : 0.0f;
                    for (uint64_t j = pb; j < pe; j += 4u) {
                        const uint64_t live = pe - j < 4u ? pe - j : 4u;
                        const int8_t* x[4];
                        for (uint64_t q = 0u; q < 4u; ++q) x[q] = c->xq + ((uint64_t)m->rows[2u * (j + (q < live ? q : 0u))] - c->x0) * columns;
                        X86_AVX2__ZZPRIVATE_Q(tile)(first, second, x, columns, sums);
                        for (uint64_t q = 0u; q < live; ++q) {
                            x86_avx2__zzpackage_tqint8_put(c, m, j + q, ch + r, sums[q], scale[0]);
                            if (two) x86_avx2__zzpackage_tqint8_put(c, m, j + q, ch + r + 1u, sums[4u + q], scale[1]);
                        }
                    }
                }
            }
        }
    }
}

/* ⭐ THE GEMV'S ROWS: four rows' integers against `x`'s, each step one load of `x` for the four. Inlined where its width is
 *   a literal, so the loop holds one kind of load. */
static X86_AVX2__ZZPRIVATE_Q_TARGET inline __attribute__((always_inline)) void X86_AVX2__ZZPRIVATE_Q(rows4)(uint32_t d, const void* const* row, const int8_t* xq, uint64_t columns,
                                                                            int32_t* sums) {
    const X86_AVX2__ZZPRIVATE_Q_V t = X86_AVX2__ZZPRIVATE_Q_TABLE4();
    X86_AVX2__ZZPRIVATE_Q_V a0 = X86_AVX2__ZZPRIVATE_Q_ZERO(), a1 = a0, a2 = a0, a3 = a0;
    const void *r0 = row[0], *r1 = row[1], *r2 = row[2], *r3 = row[3];
    for (uint64_t k = 0u; k < columns; k += X86_AVX2__ZZPRIVATE_Q_STEP) {
        const X86_AVX2__ZZPRIVATE_Q_V v = X86_AVX2__ZZPRIVATE_Q_LOAD(xq + k);
        const X86_AVX2__ZZPRIVATE_Q_V w0 = X86_AVX2__ZZPRIVATE_Q_LEVELS(d, r0, k, t), w1 = X86_AVX2__ZZPRIVATE_Q_LEVELS(d, r1, k, t);
        const X86_AVX2__ZZPRIVATE_Q_V w2 = X86_AVX2__ZZPRIVATE_Q_LEVELS(d, r2, k, t), w3 = X86_AVX2__ZZPRIVATE_Q_LEVELS(d, r3, k, t);
        a0 = X86_AVX2__ZZPRIVATE_Q_SUM(a0, X86_AVX2__ZZPRIVATE_Q_ABS(w0), X86_AVX2__ZZPRIVATE_Q_SIGN(v, w0));
        a1 = X86_AVX2__ZZPRIVATE_Q_SUM(a1, X86_AVX2__ZZPRIVATE_Q_ABS(w1), X86_AVX2__ZZPRIVATE_Q_SIGN(v, w1));
        a2 = X86_AVX2__ZZPRIVATE_Q_SUM(a2, X86_AVX2__ZZPRIVATE_Q_ABS(w2), X86_AVX2__ZZPRIVATE_Q_SIGN(v, w2));
        a3 = X86_AVX2__ZZPRIVATE_Q_SUM(a3, X86_AVX2__ZZPRIVATE_Q_ABS(w3), X86_AVX2__ZZPRIVATE_Q_SIGN(v, w3));
    }
    sums[0] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a0); sums[1] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a1);
    sums[2] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a2); sums[3] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a3);
}
/* ⭐ FOUR 4-BIT ROWS AGAINST `x` SPLIT: a step's `X86_AVX2__ZZPRIVATE_Q_STEP` bytes of codes are twice as many columns, their low
 *   nibbles the even columns and their high ones the odd, each turned into levels by one `pshufb` in place — against `x` laid a
 *   block of twice the step at a time, its even columns then its odd (`x86_avx2__zzprivate_tqint8_split`), so no level is moved
 *   back into the columns' order. */
static X86_AVX2__ZZPRIVATE_Q_TARGET inline void X86_AVX2__ZZPRIVATE_Q(rows4_split)(const uint8_t* const* row, const int8_t* xs, uint64_t columns,
                                                                                  int32_t* sums) {
    const X86_AVX2__ZZPRIVATE_Q_V t = X86_AVX2__ZZPRIVATE_Q_TABLE4();
    X86_AVX2__ZZPRIVATE_Q_V a0 = X86_AVX2__ZZPRIVATE_Q_ZERO(), a1 = a0, a2 = a0, a3 = a0;
    const uint8_t *r0 = row[0], *r1 = row[1], *r2 = row[2], *r3 = row[3];
#define X86_AVX2__ZZPRIVATE_Q_ROW(a, r) do {                                                                                  \
        const X86_AVX2__ZZPRIVATE_Q_V codes = X86_AVX2__ZZPRIVATE_Q_LOAD((r) + k / 2u);                                         \
        const X86_AVX2__ZZPRIVATE_Q_V even = X86_AVX2__ZZPRIVATE_Q_SHUFFLE(t, X86_AVX2__ZZPRIVATE_Q_LOW(codes));                 \
        const X86_AVX2__ZZPRIVATE_Q_V odd = X86_AVX2__ZZPRIVATE_Q_SHUFFLE(t, X86_AVX2__ZZPRIVATE_Q_HIGH(codes));                 \
        a = X86_AVX2__ZZPRIVATE_Q_SUM(a, X86_AVX2__ZZPRIVATE_Q_ABS(even), X86_AVX2__ZZPRIVATE_Q_SIGN(ve, even));                 \
        a = X86_AVX2__ZZPRIVATE_Q_SUM(a, X86_AVX2__ZZPRIVATE_Q_ABS(odd), X86_AVX2__ZZPRIVATE_Q_SIGN(vo, odd));                   \
    } while (0)
    for (uint64_t k = 0u; k < columns; k += 2u * X86_AVX2__ZZPRIVATE_Q_STEP) {
        const X86_AVX2__ZZPRIVATE_Q_V ve = X86_AVX2__ZZPRIVATE_Q_LOAD(xs + k), vo = X86_AVX2__ZZPRIVATE_Q_LOAD(xs + k + X86_AVX2__ZZPRIVATE_Q_STEP);
        X86_AVX2__ZZPRIVATE_Q_ROW(a0, r0); X86_AVX2__ZZPRIVATE_Q_ROW(a1, r1); X86_AVX2__ZZPRIVATE_Q_ROW(a2, r2); X86_AVX2__ZZPRIVATE_Q_ROW(a3, r3);
    }
#undef X86_AVX2__ZZPRIVATE_Q_ROW
    sums[0] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a0); sums[1] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a1);
    sums[2] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a2); sums[3] = X86_AVX2__ZZPRIVATE_Q_REDUCE(a3);
}
/* Rows `r … r + 3` of a GEMV's matrix (the last standing in past `end`): their integers. */
static X86_AVX2__ZZPRIVATE_Q_TARGET inline void X86_AVX2__ZZPRIVATE_Q(gemv_rows)(const x86_avx2__tqint8_gemv_call* c, const x86_avx2__tqint8_gemv_matrix* m,
                                                                                uint64_t r, uint64_t end, int32_t* sums) {
    const void* row[4];
    const uint64_t row_bytes = c->cols * m->d / 8u;
    for (uint64_t q = 0u; q < 4u; ++q) {
        const uint64_t at = r + q < end ? r + q : end - 1u;
        row[q] = m->d == 8u ? (const void*)(m->levels + at * c->cols) : (const void*)(m->codes + at * row_bytes);
    }
    if (m->d == 8u) X86_AVX2__ZZPRIVATE_Q(rows4)(8u, row, m->xq, c->cols, sums);
    else if (m->split != 0) X86_AVX2__ZZPRIVATE_Q(rows4_split)((const uint8_t* const*)row, m->split, c->cols, sums);
    else X86_AVX2__ZZPRIVATE_Q(rows4)(4u, row, m->xq, c->cols, sums);
}
/* ⭐ THE GEMV, A POOL BLOCK A RUN OF THE CALL'S ROWS (every matrix's, one after another): each row's answer `half((s_b · s_a)
 *   · sum)` into its matrix's place, or — a typed list's entry — through the entry's steps into its out. */
static X86_AVX2__ZZPRIVATE_Q_TARGET void X86_AVX2__ZZPRIVATE_Q(gemv)(void* a) {
    const x86_avx2__tqint8_gemv_call* c = (const x86_avx2__tqint8_gemv_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t t0 = c->total * b / n, t1 = c->total * (b + 1u) / n;
    int32_t sums[4];
    uint64_t base = 0u;
    for (uint64_t i = 0u; i < c->count; base += c->m[i].rows, ++i) {
        const x86_avx2__tqint8_gemv_matrix* m = &c->m[i];
        if (t1 <= base || t0 >= base + m->rows) continue;
        const uint64_t ra = t0 > base ? t0 - base : 0u, rb = t1 - base < m->rows ? t1 - base : m->rows;
        for (uint64_t r = ra; r < rb; r += 4u) {
            X86_AVX2__ZZPRIVATE_Q(gemv_rows)(c, m, r, rb, sums);
            for (uint64_t q = 0u; q < 4u && r + q < rb; ++q) {
                const float answer = nn_base__matrix__fast_int8_answer(
                    sums[q], nn_base__matrix__fast_int8_row_scale(x86_avx2__zzpackage_tqint8_scale_bits(m->luts, r + q)), m->sa);
                if (c->entry != 0) x86_avx2__zzpackage_products_finish(c->entry, c->steps, 0u, 0u, r + q, answer, c->over);
                else c->out[m->out_at + r + q] = nn_base__half__from_float(answer, c->over);
            }
        }
    }
}
/* ⭐ THE GEMV ONTO A RESIDUAL: a pool block a run of the `rows` rows; each row's answers of every matrix folded onto a sum from
 *   +0 with their weights, one fused multiply-add a matrix in the matrices' order, then `half(residual + sum)` — nn's steps. */
static X86_AVX2__ZZPRIVATE_Q_TARGET void X86_AVX2__ZZPRIVATE_Q(gemv_sum)(void* a) {
    const x86_avx2__tqint8_gemv_call* c = (const x86_avx2__tqint8_gemv_call*)a;
    const uint64_t b = nn__silicon__block(), n = nn__silicon__blocks();
    const uint64_t r0 = c->total * b / n, r1 = c->total * (b + 1u) / n;
    int32_t sums[4];
    for (uint64_t r = r0; r < r1; r += 4u) {
        float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint64_t i = 0u; i < c->count; ++i) {
            const x86_avx2__tqint8_gemv_matrix* m = &c->m[i];
            X86_AVX2__ZZPRIVATE_Q(gemv_rows)(c, m, r, r1, sums);
            for (uint64_t q = 0u; q < 4u && r + q < r1; ++q) {
                const float answer = nn_base__matrix__fast_int8_answer(
                    sums[q], nn_base__matrix__fast_int8_row_scale(x86_avx2__zzpackage_tqint8_scale_bits(m->luts, r + q)), m->sa);
                sum[q] = nn_base__float__multiply_add(answer, nn__silicon__half_to_float(c->weight[m->out_at]), sum[q]);
            }
        }
        for (uint64_t q = 0u; q < 4u && r + q < r1; ++q)
            c->out[r + q] = nn_base__half__from_float(nn_base__float__add(nn__silicon__half_to_float(c->residual[r + q]), sum[q]), c->over);
    }
}
#undef X86_AVX2__ZZPRIVATE_Q_LEVELS
