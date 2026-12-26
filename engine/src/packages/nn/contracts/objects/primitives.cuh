#ifndef SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_PRIMITIVES_CUH
#define SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_PRIMITIVES_CUH

/* This file needs nothing: every name in it is its own. */
#define NN__PRIMITIVES__FAULT_BOUNDS 0x4E50424Eull   /* "NPBN" — a count past what a buffer holds */
#define NN__PRIMITIVES__FAULT_NO_DEVICE 0x4E504E44ull   /* "NPND" — No Device: no runtime's doors on
                                                          the verb's silicon, or no fault word to raise into */

/* ══ ⭐⭐⭐ "NPOV" — A VALUE TOO LARGE FOR THE HALF IT IS BEING STORED IN ═════════════════════════════
 * ⚖ ARCHITECT: *"i think we hace been bitten in the past due to overflows."* ⇒ *"yes arm
 * it."*
 *
 * ⛔⛔ THE HEADROOM IS LARGE AND THAT IS NOT WHY THIS EXISTS. `MEASURED` on the real 35B over 256
 * tokens of unseen text, every module output: the worst peak activation is **109.0** against fp16's
 * ceiling of **65504** — 601x of headroom, and 0 of 634 modules anywhere near it.
 * ⇒ ★★ AND THE PROBE IS WEAKER THAN THE CLAIM IT WOULD SUPPORT, IN THREE WAYS: it is ONE input; it
 * is 256 tokens against a design context of 256k, and residual-stream peaks grow with length; and it
 * hooks module OUTPUTS, not the intermediates inside them — `swiglu`'s own ±88 clamp exists because
 * `expf` overflows, which is exactly such an intermediate.
 * ⇒ ⭐ SO THE MARGIN IS NOT THE ANSWER. `float_to_half` already BRANCHES on this case and silently
 * answers `inf`, which then propagates through every remaining layer and arrives as a wrong answer
 * with no location. The branch is already taken; making it SAY SO costs nothing on the hot path.
 * ⛳ THE SAME ARGUMENT `swiglu__impl` MAKES ABOUT ITS OWN BOUND: *"the failure mode is not a fault,
 * it is a healthy-looking answer — which is why the check is here and not left to the hardware:
 * there is no hardware event to leave it to."* An fp16 overflow is that shape exactly.
 *
 * ── ⚖⚖ *"inf for the value, keep the raise."* ───────────────────────────────────────────────────────
 * ⛔⛔ "THROWING" HAS TWO HALVES, AND ONCE A LOOP IS A KERNEL ONLY ONE OF THEM IS CHEAP. Run as a
 * launch, a body writes `over` to device memory, and reading it back costs a SYNCHRONISATION —
 * `MEASURED` gfx906: **1.654 µs to launch and keep going against 28.816 µs to launch, sync, read the
 * word back and branch. 17.4x**, and it would be paid by every buffer verb on every call whether or not
 * anything ever overflows.
 * ```
 *   the VALUE becoming an error   ⇒ NOT DONE. It is what `is_error` would test, and it is what costs
 *                                   a per-verb sync. The buffer keeps `inf`, which is what
 *                                   `float_to_half` already puts there and what IEEE says it is.
 *   the RAISE into the channel    ⇒ DONE. One write on a branch already taken, and the channel is
 *                                   read host-side at the apply boundary — a sync already paid for.
 * ```
 * ⇒ ⭐ **THE LOCALISATION THE PARAGRAPH ABOVE ASKS FOR IS THE RAISE, NOT THE VALUE.** *"arrives as a
 * wrong answer with no location"* is answered by the log; no program branches on an overflow, so
 * nothing needs the error object. ⛳ `error.cuh` already draws this line — *"the raise puts it in the
 * log where somebody watching a run will see it, the object puts it in the hands of whoever asked"* —
 * and for this fault only the first reader exists.
 * ⛳ **A REFUSAL WOULD NOT ADD A RAISE — IT WOULD ADD A HEAP ALLOCATION:** `sys__opcodes__fails`
 * reaches `sys__error__make`, which raises the same fault, so the 18 sites that raise directly skip
 * only the refusal and the object it allocates.
 *
 * ⚠ **TWO CONSEQUENCES, NEITHER HIDDEN:**
 * ① `fault__impl.cuh`'s `SYS__NOINLINE` rests on *"every raise is a refusal and every refusal returns"*,
 *   and these 18 raises fall through. Its COLD-PATH argument holds — this is one raise per VERB CALL,
 *   not per element, on a path `MEASURED` at 601x of headroom — but the stated falsifier is partly met
 *   and says so at its own site.
 * ② The channel is SINGLE-SLOT and LAST-WINS. An overflow does not stop the program, so a later fault
 *   overwrites its word. `raised` COUNTS, so a run reports how many happened and the last one's
 *   identity — the same shape any multi-fault run has. */
#define NN__PRIMITIVES__FAULT_OVERFLOW 0x4E504F56ull  /* "NPOV" */

/* ══ ⭐⭐⭐ AN ELEMENT IS TWO BYTES — ⚖ RULED ═══════════════════════════════════════════════
 *
 * ⚖ ARCHITECT: *"lets move to a fp16 setup"* … *"b, but keep the fp32 accumulator"*.
 *
 * ⭐⭐ THE WHOLE LIBRARY'S STORAGE TYPE IS THIS ONE CONSTANT AND THE CASTS THAT READ IT, AND THAT IS
 *   WHY THE CHANGE WAS CHEAP: `nn__buffer` has NEVER known its element type — `room` answers an
 *   address and a BYTE count, and each verb casts for itself. `MEASURED` at the change: `float`
 *   appears in exactly four impl files and ZERO times in `buffer__{header,impl}.cuh`.
 *   ⇒ ★★ THE POOL DID NOT MOVE. The same property that let one `else if` in `room` give every compute
 *   verb pages let one constant here give every compute verb halves.
 *
 * ⛔⛔ STORAGE IS fp16; ARITHMETIC IS NOT. Every verb loads to `float`, computes in `float` and
 *   converts once on the way out. ⚖ *"keep the fp32 accumulator"* — a 2048-term reduction in fp16
 *   loses more to its accumulator than q8 loses to quantisation, which would make the whole width
 *   ladder unreadable. The rule is: **the array is half, the register is float.**
 *
 * ⛳ AND THE ONE PLACE THAT RULE IS NOT OBVIOUSLY SATISFIABLE IS THE BUTTERFLY, WHERE THE ACCUMULATOR
 *   *IS* THE ARRAY — `nn_base__vector__hadamard_rotate_body` rewrites its output `log2(n)` times, so
 *   fp16 storage rounds eleven times at n=2048. `MEASURED` rather than argued: **0.07%
 *   relative error on four real q_proj rows, against 9.7% for q4 itself** — 1/140th of the error
 *   budget it sits inside. ⇒ ★ IT NEEDED NO fp32 SCRATCH, and the reason to record the number is that
 *   the obvious remedy (a scratch array of `n` floats) would have cost a span allocation for nothing.
 */
#define NN__PRIMITIVES__ELEMENT_BYTES 2ull

/* ══ A VECTOR: A BUFFER OR A VIEW THAT KNOWS ITS ELEMENTS ═════════════════════════════════════════════
 * ⚖ 2026-12-05 *"shall we make the vector be an extension of buffer?"* — a vector is an `nn__buffer` or an
 * `nn__weights` view that records what its elements are and how many, in one word, its SHAPE: the buffer's
 * datatype in the top byte (`nn__buffer__datatype__vector`, or 0 for bytes nobody typed), the vector's datatype in
 * the next (`nn__vector__datatype__fp16` …), the bytes it uses below. A buffer the pool handed out by bytes
 * (`nn__buffer__getnew`) records none: its room is its class's, and a verb counts it in 2-byte units. A verb given
 * vectors reads the count from them, and refuses vectors whose lengths differ or whose datatype is not the one it
 * computes in. ⚖ *"it should be nn__vector__datatype__fp16 tho so it reads javalike"*: the names a program writes
 * for these numbers are nn's constants (`contracts/macros/language_contract__constants.cuh`). */
#define NN__BUFFER__DATATYPE_NONE    0ull   /* bytes nobody typed                                          */
#define NN__BUFFER__DATATYPE_VECTOR  1ull   /* a vector: its datatype and its length recorded              */
/* ⭐ THE DATATYPES — ONE LIST FOR A VECTOR'S ELEMENTS AND A MATRIX'S VALUES. ⚖ 2026-12-05 *"if turboquant needs to be
 * expressed as turboquant_4bit and turboquant_8bit then we need to modify the heap object. it should have the same data
 * types as the vector"*: TurboQuant a datatype a width (its codes' bits), so a matrix records one datatype and nothing
 * beside it. A vector's elements are fp16, fp32, bytes or int32; a matrix's values fp16, fp32 or TurboQuant at a width (at 16
 * bits TurboQuant's code is the weight's own half: an fp16 matrix). */
#define NN__DATATYPE_NONE             0ull   /* not a vector: counted in 2-byte units                       */
#define NN__DATATYPE_FP16             1ull   /* IEEE half precision: a sign, 5 bits of exponent, 10 of fraction */
#define NN__DATATYPE_FP32             2ull   /* IEEE single precision                                       */
#define NN__DATATYPE_BYTE             3ull   /* bytes: packed planes, codes, anything read a byte at a time */
#define NN__DATATYPE_TQ1  4ull   /* TurboQuant's codes at 1 bit a weight, one fp16 scale a row  */
#define NN__DATATYPE_TQ2  5ull
#define NN__DATATYPE_TQ3  6ull
#define NN__DATATYPE_TQ4  7ull
#define NN__DATATYPE_TQ5  8ull
#define NN__DATATYPE_TQ8  9ull
/* ⚖ 2026-12-05 *"yes with the int32 value in the vector"*: a vector of places or indices — a row's place in a reorder. */
#define NN__DATATYPE_INT32           10ull   /* two's-complement 32-bit integers                            */
/* ⚖ 2026-12-06 *"i think we need a tqfp16 vector data type, so we dont need to compress and decompress vectors all of the
 * time for no reason, especially if the operations are chained"*: halves in the pack's rotated basis — each row turned by
 * the pack's rotation, as the codec turned the matrices before coding them. A TurboQuant row decodes into it, it encodes
 * into one, and an input turned once is read by every product of the matrices the codec turned. */
#define NN__DATATYPE_TQFP16          11ull   /* fp16 values in the pack's rotated basis                      */
/* ⚖ 2026-12-21 *"if the datatype on the output buffer is tqint8 then the gemv/gemm also quantizes"* (NN-314): int8 levels,
 * the matrix's layout — its values one byte each, beside a plane of one fp32 scale a row (a vector's, its one row's). A
 * vector's scale is `s_a = half(m) / 127`, `m` its largest magnitude as a half (▶ `kernels.cuh`'s fastGEMVint8); a matrix
 * row's `s_b = s_r / 127` from its TurboQuant scale. A value is its level times its scale. */
#define NN__DATATYPE_TQINT8          12ull   /* int8 levels, one fp32 scale a row                            */
#define NN__DATATYPES                13ull
#define NN__DATATYPE_IS_ELEMENT(datatype) \
    (((datatype) >= NN__DATATYPE_FP16 && (datatype) <= NN__DATATYPE_BYTE) || (datatype) == NN__DATATYPE_INT32 \
     || (datatype) == NN__DATATYPE_TQFP16)
#define NN__DATATYPE_IS_TURBOQUANT(datatype) \
    ((datatype) >= NN__DATATYPE_TQ1 && (datatype) <= NN__DATATYPE_TQ8)
/* A TurboQuant datatype's bits a weight, and the datatype of a width the codec defines below 16 (else NONE). */
#define NN__DATATYPE_TURBOQUANT_BITS(datatype) \
    ((datatype) == NN__DATATYPE_TQ8 ? 8ull : (datatype) - NN__DATATYPE_TQ1 + 1ull)
#define NN__DATATYPE_OF_TURBOQUANT_BITS(bits) \
    ((bits) == 8ull ? NN__DATATYPE_TQ8 : (bits) >= 1ull && (bits) <= 5ull \
        ? NN__DATATYPE_TQ1 + (bits) - 1ull : NN__DATATYPE_NONE)
/* A vector element's bytes — and NONE's 2-byte unit. */
#define NN__DATATYPE_WIDTH(datatype)  \
    ((datatype) == NN__DATATYPE_FP32 || (datatype) == NN__DATATYPE_INT32 ? 4ull : (datatype) == NN__DATATYPE_BYTE ? 1ull : 2ull)

#define NN__SHAPE__BYTES_MASK          0x0000FFFFFFFFFFFFull
#define NN__SHAPE_OF_BYTES(bytes)      ((uint64_t)(bytes) & NN__SHAPE__BYTES_MASK)
#define NN__SHAPE_OF_VECTOR(datatype, bytes) \
    ((NN__BUFFER__DATATYPE_VECTOR << 56) | (((uint64_t)(datatype) & 0xFFull) << 48) | NN__SHAPE_OF_BYTES(bytes))
#define NN__SHAPE__BUFFER_DATATYPE(shape)  ((uint64_t)(shape) >> 56)
#define NN__SHAPE__VECTOR_DATATYPE(shape)  (((uint64_t)(shape) >> 48) & 0xFFull)
#define NN__SHAPE__BYTES(shape)            ((uint64_t)(shape) & NN__SHAPE__BYTES_MASK)

#define NN__PRIMITIVES__FAULT_LENGTH   0x4E504C4Eull   /* "NPLN" — vectors given together whose lengths differ  */
#define NN__PRIMITIVES__FAULT_DATATYPE 0x4E504454ull   /* "NPDT" — not a vector of the datatype the verb computes
                                                          in: another datatype, or a buffer nobody typed        */

#endif /* SILVANN__PACKAGES_NN_CONTRACTS_OBJECTS_PRIMITIVES_CUH */
