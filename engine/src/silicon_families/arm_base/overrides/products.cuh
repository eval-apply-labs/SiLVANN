#ifndef SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_PRODUCTS_CUH
#define SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_PRODUCTS_CUH
/* ══ ⭐⭐ THE TYPED LIST OF PRODUCTS — `nn__vector__products` (src/docs/design/nn_six_products_contracts.md §2, §2b, §4, §5) ══
 * nn's definition (`nn_base__vector__products_entries_body`), in the list's order, so two entries adding into one out land in
 *   it — a run of exact entries over one input in one launch where none reads what another writes (▶ `products_joins`), as
 *   x86_avx2 answers it:
 *   exact and fast float  a plain entry whose `b` is tq4, tq8 or halves in whole 32-column runs and whose `a` is halves: each row
 *                         this family's exact GEMV's row in nn's order (▶ `arm_base__zzpackage_ruled_dot`) through the view's
 *                         stride, times the row's scale (none for halves) — so a list gives nn's body's bytes and the bytes
 *                         the verbs it stands for give here, its every row the one-matrix and grouped GEMV doors' row; a
 *                         GEMV's fast float answer is the exact one (§7);
 *   fast int8             a plain entry whose `b` is tq4 or tq8 in whole rows and whose `a` is halves: fastGEMVint8 (▶ int8.cuh);
 *   then each answer through the entry's steps and its one store (▶ `arm_base__zzpackage_products_finish`). Anything else — a
 *   routed entry, a column view of `b` for int8, a tqint8 operand, another width — is nn's body over the entry's place. Where an
 *   out is quantised, nn's second pass after every entry.
 * The exact rows are this family's exact GEMV's, whose sum is NN-290's order (▶ nn.cuh): a list's exact entry is nn's body's
 *   bytes, as the GEMV doors are, and so bit for bit with the verbs. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <arm_neon.h>
#include <stdint.h>
#include "int8.cuh"         /* the views' measures, an answer's finish, fastGEMVint8 */

#define ARM_BASE__ZZPRIVATE_PRODUCTS_RUN 8u      /* entries a launch at the most */
#define ARM_BASE__ZZPRIVATE_PRODUCTS_UNIT 64u    /* rows a unit of a launch */
typedef struct arm_base__products_job {
    const nn__products_entry* e;
    const uint8_t* codes; const uint8_t* scales; uint64_t stride, rows, d;
} arm_base__products_job;
typedef struct arm_base__products_call {
    arm_base__products_job job[ARM_BASE__ZZPRIVATE_PRODUCTS_RUN]; uint64_t count, units;
    const nn__products_step* steps; const float* xl[3]; uint64_t cols; unsigned int* over;
} arm_base__products_call;
static inline uint64_t arm_base__zzprivate_products_units(uint64_t rows) {
    return (rows + ARM_BASE__ZZPRIVATE_PRODUCTS_UNIT - 1u) / ARM_BASE__ZZPRIVATE_PRODUCTS_UNIT;
}
/* A pool block: a run of the call's units of 64 rows, every entry's one after another, each row the exact GEMV's. */
static void arm_base__zzprivate_products_exact(void* a) {
    const arm_base__products_call* c = (const arm_base__products_call*)a;
    const arm_base__ruled_tables t = arm_base__zzpackage_ruled;
    uint64_t t0, t1; arm_base__zzpackage_rows(c->units, &t0, &t1);
    uint64_t i = 0u, base = 0u;
    for (uint64_t u = t0; u < t1; ++u) {
        while (u >= base + arm_base__zzprivate_products_units(c->job[i].rows)) { base += arm_base__zzprivate_products_units(c->job[i].rows); ++i; }
        const arm_base__products_job* j = &c->job[i];
        for (uint64_t r = (u - base) * ARM_BASE__ZZPRIVATE_PRODUCTS_UNIT; r < (u - base + 1u) * ARM_BASE__ZZPRIVATE_PRODUCTS_UNIT && r < j->rows; ++r) {
            const float dot = arm_base__zzpackage_ruled_dot(j->d, j->codes + r * j->stride, c->xl[arm_base__zzpackage_xl_index(j->d)], c->cols, &t);
            const float scaled = j->d == 16u ? dot : nn_base__float__multiply(dot, arm_base__zzpackage_row_scale(j->scales, r));
            arm_base__zzpackage_products_finish(j->e, c->steps, 0u, 0u, r, scaled, c->over);
        }
    }
}
/* An entry's `b` width for the exact rows: 4, 8 or 16 where it fits them (whole 32-column runs, `a` halves of `b`'s width), else 0. */
static inline uint64_t arm_base__zzprivate_products_exact_width(const nn__products_entry* e) {
    if (e->pairs != 0u || e->a.format != NN__DATATYPE_FP16 || e->b.rows == 0u || e->contract == NN__PRODUCTS__CONTRACT_FAST_INT8) return 0u;
    if (e->live != 0u || e->state != 0u || e->b.scales_stride != 0u || e->a.rows != 1u || e->causal_group != 0u || e->transposed != 0u)
        return 0u;   /* a KV cache's head, a softmax's, a GEMM's, a causal or a transposed entry: nn's body */
    const uint64_t columns = e->b.columns;
    const uint64_t d = e->b.format == NN__DATATYPE_TQ4 ? 4u : e->b.format == NN__DATATYPE_TQ8 ? 8u : e->b.format == NN__DATATYPE_FP16 ? 16u : 0u;
    if (d == 0u || !arm_base__zzpackage_ruled_fits(d) || columns == 0u || columns % 32u != 0u || columns > ARM_BASE__ZZPRIVATE_GEMM_COLS
     || e->a.columns != columns) return 0u;
    return d;
}
/* The bytes an entry's out may write: its parent's rows from the view's first. */
static inline void arm_base__zzprivate_products_out_span(const nn__products_entry* e, uint64_t* from, uint64_t* to) {
    *from = e->out.at + e->out.row_start * e->out.stride;
    *to = e->out.at + e->out.height * e->out.stride;
    if (e->scratch != 0u) { if (e->scratch < *from) *from = e->scratch; }
}
/* ⛳ ENTRIES OVER ONE `x` IN ONE LAUNCH: a run of exact entries reading the same input — a site's projections — widens `x` once
 *   and deals all their rows to the pool, as the grouped GEMV deals its groups'. Each entry's answers are its own, so a run
 *   gives the bits entry by entry gives, where no entry of it reads what an earlier one of it writes: a run takes no step that
 *   reads its out (accumulate, decay), and an entry joins only where its input and its steps' vectors lie past every out the
 *   run writes. */
static inline bool arm_base__zzprivate_products_joins(const arm_base__products_call* c, const nn__products_entry* e, const nn__products_step* steps,
                                                      uint64_t x_at) {
    for (uint64_t k = 0u; k < e->steps; ++k) {
        const uint64_t kind = steps[e->steps_at + k].kind;
        if (kind == NN__PRODUCTS__STEP_ACCUMULATE || kind == NN__PRODUCTS__STEP_DECAY) return false;
    }
    for (uint64_t i = 0u; i < c->count; ++i) {
        uint64_t from = 0u, to = 0u;
        arm_base__zzprivate_products_out_span(c->job[i].e, &from, &to);
        if (x_at < to && x_at + 2u * e->a.columns > from) return false;
        for (uint64_t k = 0u; k < e->steps; ++k) {
            const uint64_t kind = steps[e->steps_at + k].kind, p = steps[e->steps_at + k].parameter;
            const bool vector = kind == NN__PRODUCTS__STEP_BIAS || kind == NN__PRODUCTS__STEP_SCALE_FEATURE || kind == NN__PRODUCTS__STEP_SCALE_POSITION
                             || kind == NN__PRODUCTS__STEP_GATE_SIGMOID || kind == NN__PRODUCTS__STEP_GATE_SILU || kind == NN__PRODUCTS__STEP_GATE;
            if (vector && p >= from && p < to) return false;
        }
    }
    return true;
}
/* The run of exact entries from `k` over one `x`: widened once, every row on the pool. Answers the entries it took (0: none). */
static inline uint64_t arm_base__zzprivate_products_exact_run(const nn__products_entry* entries, uint64_t k, uint64_t count, const nn__products_step* steps,
                                                              unsigned int* overflowed) {
    const nn__products_entry* first = &entries[k];
    const uint64_t columns = first->b.columns;
    const uint64_t x_at = arm_base__zzpackage_products_row(&first->a, 0u);
    if (arm_base__zzprivate_products_exact_width(first) == 0u || !arm_base__zzpackage_xl_room_for(columns)) return 0u;
    arm_base__products_call c = {};
    for (uint64_t n = k; n < count && c.count < ARM_BASE__ZZPRIVATE_PRODUCTS_RUN; ++n) {
        const nn__products_entry* e = &entries[n];
        const uint64_t d = arm_base__zzprivate_products_exact_width(e);
        if (d == 0u || e->b.columns != columns || arm_base__zzpackage_products_row(&e->a, 0u) != x_at) break;
        if (c.count != 0u && !arm_base__zzprivate_products_joins(&c, e, steps, x_at)) break;
        arm_base__products_job* j = &c.job[c.count++];
        j->e = e; j->d = d; j->rows = e->b.rows; j->stride = e->b.stride;
        j->codes = (const uint8_t*)(uintptr_t)arm_base__zzpackage_products_row(&e->b, 0u);
        j->scales = d == 16u ? 0 : (const uint8_t*)(uintptr_t)e->b.scales + 2u * e->b.row_start;
        c.units += arm_base__zzprivate_products_units(j->rows);
    }
    (void)arm_base__zzpackage_start();
    for (uint64_t d = 4u; d <= 16u; d *= 2u) {   /* `x` laid for every width the run's entries read */
        bool used = false;
        for (uint64_t i = 0u; i < c.count; ++i) used = used || c.job[i].d == d;
        c.xl[arm_base__zzpackage_xl_index(d)] = used ? arm_base__zzpackage_lay_x((const uint16_t*)(uintptr_t)x_at, 1u, columns, d) : 0;
    }
    c.steps = steps; c.cols = columns; c.over = overflowed;
    arm_base__zzpackage_run_every(arm_base__zzpackage_blocks_for(c.units), arm_base__zzprivate_products_exact, &c);
    return c.count;
}
/* An int8 entry by fastGEMVint8 where it takes it: `b` tq4 or tq8 in whole rows, `a` halves. True where it ran. */
static inline bool arm_base__zzprivate_products_int8(const nn__products_entry* e, const nn__products_step* steps, unsigned int* overflowed) {
    if (e->pairs != 0u || e->a.format != NN__DATATYPE_FP16 || e->b.rows == 0u || e->contract != NN__PRODUCTS__CONTRACT_FAST_INT8) return false;
    if (e->live != 0u || e->state != 0u || e->b.scales_stride != 0u || e->a.rows != 1u || e->causal_group != 0u || e->transposed != 0u)
        return false;   /* a KV cache's head, a softmax's, a GEMM's, a causal or a transposed entry: nn's body */
    const uint64_t columns = e->b.columns, d = e->b.format == NN__DATATYPE_TQ4 ? 4u : e->b.format == NN__DATATYPE_TQ8 ? 8u : 0u;
    if (d == 0u || e->a.columns != columns || e->b.column_start != 0u || e->b.stride != nn__turboquant__row_bytes(d, columns)) return false;
    arm_base__tqint8_gemv_call c = {};
    c.m[0].codes = (const uint8_t*)(uintptr_t)arm_base__zzpackage_products_row(&e->b, 0u);
    c.m[0].luts = (const uint8_t*)(uintptr_t)e->b.scales + 2u * e->b.row_start;
    c.m[0].rows = e->b.rows; c.m[0].d = d; c.m[0].out_at = 0u; c.count = 1u;
    c.entry = e; c.steps = steps; c.over = overflowed;
    return arm_base__zzpackage_tqint8_gemv(&c, (const uint16_t*)(uintptr_t)arm_base__zzpackage_products_row(&e->a, 0u), columns, false, false);
}
static void nn_arm_base__vector__products(nn__products_table* table, unsigned int* overflowed) {
    const nn__products_entry* entries = (const nn__products_entry*)(uintptr_t)table->entries_ram;
    const nn__products_step* steps = (const nn__products_step*)(uintptr_t)table->steps_ram;
    bool quantised = false;
    for (uint64_t k = 0u; k < table->count; ++k) {
        const uint64_t f = entries[k].out.format;
        quantised = quantised || f == NN__DATATYPE_TQINT8 || f == NN__DATATYPE_TQ4 || f == NN__DATATYPE_TQ8;
    }
    for (uint64_t k = 0u; k < table->count;) {
        const nn__products_entry* e = &entries[k];
        const uint64_t took = arm_base__zzprivate_products_exact_run(entries, k, table->count, steps, overflowed);
        if (took != 0u) { k += took; continue; }
        if (arm_base__zzprivate_products_int8(e, steps, overflowed)) { ++k; continue; }
        arm_base__zzpackage_arm_say("a typed list's entry", e->pairs != 0u ? "routed: nn's body" : "its operands: nn's body", e->b.format, e->b.rows,
                                    e->b.columns);
        const uint64_t chosen = k;
        nn_base__vector__products_entries((const nn__products_entry*)(uintptr_t)table->entries, &chosen, 1u, (const nn__products_step*)(uintptr_t)table->steps,
                                          (const nn__operand*)(uintptr_t)table->matrices, overflowed);
        ++k;
    }
    if (quantised) nn_base__vector__products_quantise((const nn__products_entry*)(uintptr_t)table->entries, 0, table->count, overflowed);
    if (table->softmax != 0u) nn_base__vector__products_softmax((const nn__products_entry*)(uintptr_t)table->entries, 0, table->count, overflowed);
}

#endif /* SILVANN__SILICON_FAMILIES_ARM_BASE_OVERRIDES_PRODUCTS_CUH */
