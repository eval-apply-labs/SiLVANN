#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_TURBOQUANT__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_TURBOQUANT__ABI_CUH
/* ══ TurboQuant's DECODE AND GEMV, ON THE PROGRAM'S SIDE ═════════════════════════════════════════════
 * The checks are their bodies' in `turboquant__impl.cuh`, plus one more: whether every row lies inside
 * the rooms it was given. It is the body's own `false`, and it depends on nothing but sizes —
 * `nn__turboquant__zzpackage_row` compares `row_bytes(d, cols)` with the two rooms, and the last row is
 * the one that reaches furthest — so it is asked here, before anything launches, and the doors carry no
 * result. ⛳ A refused call writes nothing, where a refusal inside the body would come mid-matrix, after
 * the rows before the bad one. ▶ `vector__abi.cuh` for the shape and the other refusals. */

#include "../doors.cuh"

/* Every row of a `rows`-row matrix at width `d` inside `w_room` bytes of codes and `l_room` of scales:
 * the last row's location, asked the way the kernel asks it. */
static inline bool nn__turboquant__zzprivate_rows_fit(uint64_t w_at, uint64_t w_room, uint64_t l_at,
                                                            uint64_t l_room, uint64_t d, uint64_t rows,
                                                            uint64_t cols) {
    const uint8_t *row_base = 0, *lut_base = 0;
    return nn__turboquant__zzpackage_row((const uint8_t*)(uintptr_t)w_at, w_room, (const uint8_t*)(uintptr_t)l_at,
                                         l_room, d, rows - 1ull, cols, &row_base, &lut_base);
}

/* ── ⭐⭐ THE GEMV — `out[r] = Σ_c W[r][c] * x[c]`, WITHOUT EVER MATERIALISING W ───────────────────────
 *
 * ⭐ THIS IS WHAT THE COMPRESSION IS FOR. `decode` proves the layout is read correctly and costs
 * `rows × cols` floats of scratch to do it; a 2048×4096 expert is 32 MiB dense against ~4 MiB packed.
 * ⇒ ★ A CODEC THAT MUST EXPAND BEFORE IT CAN MULTIPLY HAS SPENT THE SAVING IT EXISTS TO MAKE. The
 * weight is decoded into a REGISTER and consumed in the same expression.
 *
 * ⛔⛔ THE ACCUMULATOR IS fp32 — matching the old tree's `psum` and the reference — BUT THE ORDER IS
 * NOT SOMETHING THIS SOURCE GETS TO DECIDE, AND AN EARLIER VERSION OF THIS COMMENT CLAIMED IT WAS.
 * `MEASURED` with a fixture built to tell: `2^24` followed by seven 1.0s over a row of all
 * +1 weights. Summed in the written order the trailing ones are each lost and the answer is 16777216;
 * summed any other way they survive and it is 16777224. **The device answered 16777224**, from this
 * loop, with no `-ffast-math` anywhere in the build — only `-O3`.
 * ⇒ ★★ A REDUCTION'S ORDER IS NOT PINNED BY THE ORDER IT IS WRITTEN IN.
 * ⛳⛳ AND THAT IS A NARROWER CLAIM THAN IT FIRST SOUNDS — ⚖ the architect pushed back and was right.
 * TWO THINGS WERE BEING CONFLATED:
 * ```
 *   run-to-run coherence    TRUE.  The compiler picks an order at COMPILE time and bakes it into the
 *                                  binary. `MEASURED`: two full device-suite runs differ in exactly
 *                                  ONE line, and it is a `hipMalloc` address.
 *   source-order fidelity   FALSE. The executed order is not the written order.
 * ```
 * ⇒ ★ SO REPEATABILITY IS UNTOUCHED. What is lost is only agreement with an EXTERNAL reference that
 * assumes the written order — and the one place that bites is ACROSS BINARIES, where a different runtime
 * or compiler may choose differently. ⛳ The old tree already knew: `device_math.cuh:59` — *"Cross-arch
 * fp is never bit-identical anyway; Phase-4 verifies by data."*
 * ⭐ AND THE HARDWARE'S OWN PRIMITIVE IS ALREADY PAIRWISE: `fdot2(half2, half2, float)` folds TWO
 * products per instruction, so a linear left-to-right sum was never the shape the silicon prefers.
 * The reassociation is the arithmetic fitting the machine, not the compiler being clever.
 * ⛳ WHAT REMAINS TRUE AND IS WORTH KEEPING: the accumulator's WIDTH is a real choice (fp32, not
 * double), because a wider one would disagree with the reference by more than rounding. Width is
 * decidable here; order is not.
 *
 * ⛳ AND IT IS A GEMV AND NOT A GEMM, DELIBERATELY. A model decodes one token at a time through these
 * weights; the batched form is a different verb with a different tiling, and inventing it now would be
 * a shape nothing has asked for. ⚖ *"import it as is"* applies here too. */
/* `(nn__turboquant__gemv codes scales x out rows cols d)` — MARKED FOR RETIREMENT (→ nn__vector__matrix_multiply_vector): `out = W x`, each weight decoded where it is
 * used and never stored. */
static sys__heap_node nn_abi__turboquant__gemv(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t w_at = 0, l_at = 0, x_at = 0, d_at = 0, w_room = 0, l_room = 0, x_room = 0, d_room = 0;
    if (argv[4].dtype != SYS__KIND__VALUE_INT || argv[5].dtype != SYS__KIND__VALUE_INT
     || argv[6].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &w_at, &w_room)
     || !nn__primitives__room(&argv[1], &l_at, &l_room)
     || !nn__primitives__room(&argv[2], &x_at, &x_room)
     || !nn__primitives__room(&argv[3], &d_at, &d_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t rows = argv[4].args[0], cols = argv[5].args[0], d = argv[6].args[0];
    if (rows == 0ull || cols == 0ull) return sys__engine__abi__error(NN__TURBOQUANT__FAULT_BOUNDS);
    if (!nn__turboquant__rate_is_known(d)) return sys__engine__abi__error(NN__TURBOQUANT__FAULT_RATE);
    if (!nn__primitives__fits(cols, x_room) || !nn__primitives__fits(rows, d_room))
        return sys__engine__abi__error(NN__TURBOQUANT__FAULT_BOUNDS);
    if (!nn__turboquant__zzprivate_rows_fit(w_at, w_room, l_at, l_room, d, rows, cols))
        return sys__engine__abi__error(nn__turboquant__zzpackage_fault_for(d));

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)d_at, (const uint8_t*)(uintptr_t)w_at, w_room, (const uint8_t*)(uintptr_t)l_at, l_room,
                           (const uint16_t*)(uintptr_t)x_at, d, rows, cols, ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}

/* `(nn__turboquant__gemv_n codes scales x out rows cols d n)` — MARKED FOR RETIREMENT (→ nn__matrix__matrix_multiply): `nn__turboquant__gemv` for `n` inputs (1 … 4), `x`'s rows
 * `cols` apart and `out`'s `rows` apart, each answer the one-input verb's to the bit: the matrix read once for all of them
 * (a draft's check, both positions through the head). ▶ nn's `nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16`. */
static sys__heap_node nn_abi__turboquant__gemv_n(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t w_at = 0, l_at = 0, x_at = 0, d_at = 0, w_room = 0, l_room = 0, x_room = 0, d_room = 0;
    if (argv[4].dtype != SYS__KIND__VALUE_INT || argv[5].dtype != SYS__KIND__VALUE_INT
     || argv[6].dtype != SYS__KIND__VALUE_INT || argv[7].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &w_at, &w_room)
     || !nn__primitives__room(&argv[1], &l_at, &l_room)
     || !nn__primitives__room(&argv[2], &x_at, &x_room)
     || !nn__primitives__room(&argv[3], &d_at, &d_room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t rows = argv[4].args[0], cols = argv[5].args[0], d = argv[6].args[0], n = argv[7].args[0];
    if (rows == 0ull || cols == 0ull || n == 0ull || n > 4ull) return sys__engine__abi__error(NN__TURBOQUANT__FAULT_BOUNDS);
    if (!nn__turboquant__rate_is_known(d)) return sys__engine__abi__error(NN__TURBOQUANT__FAULT_RATE);
    if (!nn__primitives__fits(n * cols, x_room) || !nn__primitives__fits(n * rows, d_room))
        return sys__engine__abi__error(NN__TURBOQUANT__FAULT_BOUNDS);
    if (!nn__turboquant__zzprivate_rows_fit(w_at, w_room, l_at, l_room, d, rows, cols))
        return sys__engine__abi__error(nn__turboquant__zzpackage_fault_for(d));

    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn__matrix_groups g = {};
    g.codes[0] = w_at; g.luts[0] = l_at; g.rows[0] = rows; g.d[0] = d; g.out_at[0] = 0u; g.count = 1u;
    nn->nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)d_at, g, (const uint16_t*)(uintptr_t)x_at, cols, n, rows, ctx->fault_word);
    return nn_abi__answer__operand(&argv[3]);
}

SYS__ENGINE__ABI__ENTRY(nn_abi__turboquant__gemv)
SYS__ENGINE__ABI__ENTRY(nn_abi__turboquant__gemv_n)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_TURBOQUANT__ABI_CUH */
