/* ══ THE INT8 BODIES ON AVX-512 — ONE TEXT, BUILT TWICE ════════════════════════════════════════════════════════════
 * No guard: `nn.cuh` includes this file twice, after the calls, structures and helpers it reads, and says each time how
 * it is built —
 *   X86_AVX2__ZZPRIVATE_I8(name)         a body's name: `x86_avx2__zzpackage_<name>_512`, or `_vnni`
 *   X86_AVX2__ZZPRIVATE_I8_TARGET        what it is compiled for: AVX-512 F, BW, VL and DQ, or those and VNNI
 *   X86_AVX2__ZZPRIVATE_I8_DOT(u, s)     the 32-bit lanes of 64 bytes' products, unsigned `u` by signed `s`, four bytes a
 *                                        lane: `maddubs` then `madd` over ones, or VNNI's `dpbusd` from zero
 *   X86_AVX2__ZZPRIVATE_I8_SUM(a, u, s)  the same added onto `a`: and `add`, or `dpbusd` onto `a`
 * ⭐ THE SAME BYTES EITHER WAY, `REASONED`: `u` is a level's magnitude, at most 128, and `s` an activation quantised to
 *   ±127 with the level's sign, so a pair's sum in `maddubs` is at most 2 × 128 × 127 = 32,512 and never saturates its
 *   16 bits; `madd` then adds two pairs into the lane `dpbusd` adds the same four products into, exactly — integers.
 *   `MEASURED` (measurements/2026-11-06_vnni_dl380.md): the doors' outputs byte for byte, and GLM's logits bit for bit. */

/* ── the int8 gemvs ── */
/* One 4-bit row against `x` quantised in blocks of 32 — the int8 gemv's (`int8_4`).
 * The row two ahead — `cols` bytes on, a row being `cols / 2` — is fetched into L2 as this one is read: a prefetch never
 * faults, so past a thread's last row or a matrix's it costs nothing, and the arithmetic is untouched. `MEASURED`
 * (measurements/2026-10-30_nn145_threads_dl380.md, a Gold 6132 socket, GLM's gate+up over memory no call has read): one
 * core 7.8 -> 12.1 GB/s, as fast as a plain read; seven 54 -> 72; fourteen 78 either way, the socket's memory. */
static X86_AVX2__ZZPRIVATE_I8_TARGET inline float X86_AVX2__ZZPRIVATE_I8(dot_i8_4)(const uint8_t* row, const int8_t* xq, const float* xs, uint64_t cols,
                                                                                __m512i t8) {
    const __m512i nibbles = _mm512_set1_epi16(0x0F0F);
    __m512 acc = _mm512_setzero_ps();
    uint64_t k = 0;
    for (; k + 64u <= cols; k += 64u) {
        _mm_prefetch((const char*)(row + k / 2u + cols), _MM_HINT_T1);
        const __m512i u = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(row + k / 2u)));
        /* (u | u << 4) & 0x0F0F: the low nibble in the word's first byte, the high one in its second — the columns' order */
        const __m512i idx = _mm512_ternarylogic_epi32(u, _mm512_slli_epi16(u, 4), nibbles, 0xA8);
        const __m512i w = _mm512_shuffle_epi8(t8, idx);
        const __m512i q = _mm512_loadu_si512((const void*)(xq + k));
        const __m512i sq = _mm512_mask_sub_epi8(q, _mm512_movepi8_mask(w), _mm512_setzero_si512(), q);
        const __m512i p = X86_AVX2__ZZPRIVATE_I8_DOT(_mm512_abs_epi8(w), sq);
        const __m512 s = _mm512_insertf32x8(_mm512_set1_ps(xs[k / 32u]), _mm256_set1_ps(xs[k / 32u + 1u]), 1);
        acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s, acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    if (k < cols) {                                     /* a last block of 32, as the AVX2 body has it */
        const __m128i fifteen = _mm_set1_epi8(15);
        const __m128i v = _mm_loadu_si128((const __m128i*)(row + k / 2u));
        const __m128i lo = _mm_and_si128(v, fifteen), hi = _mm_and_si128(_mm_srli_epi16(v, 4), fifteen);
        const __m256i w = _mm256_shuffle_epi8(_mm512_castsi512_si256(t8), _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi)));
        const __m256i q = _mm256_loadu_si256((const __m256i*)(xq + k));
        const __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(q, w));
        sum += x86_avx2__zzpackage_hsum(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(1))), _mm256_set1_ps(xs[k / 32u])));
    }
    return sum;
}
static X86_AVX2__ZZPRIVATE_I8_TARGET inline __m512i X86_AVX2__ZZPRIVATE_I8(table_i8)(void) {
    return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)nn_base__turboquant__levels_int8(4u)));
}
static X86_AVX2__ZZPRIVATE_I8_TARGET void X86_AVX2__ZZPRIVATE_I8(int8_4)(void* a) {
    const x86_avx2__gemv_call* c = (const x86_avx2__gemv_call*)a;
    const __m512i t8 = X86_AVX2__ZZPRIVATE_I8(table_i8)();
    uint64_t r0, r1; x86_avx2__zzpackage_rows(c, &r0, &r1);
    for (uint64_t r = r0; r < r1; ++r)
        x86_avx2__zzpackage_write(c, r, X86_AVX2__ZZPRIVATE_I8(dot_i8_4)(c->weights + r * c->row_bytes, c->xq, c->xs, c->cols, t8)
                                        * x86_avx2__zzpackage_row_scale(c->luts, r) / 127.0f);
}
