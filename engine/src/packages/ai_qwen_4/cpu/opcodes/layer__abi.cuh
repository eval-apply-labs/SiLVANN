#ifndef SILVANN__PACKAGES_AI_QWEN_4_CPU_OPCODES_LAYER__ABI_CUH
#define SILVANN__PACKAGES_AI_QWEN_4_CPU_OPCODES_LAYER__ABI_CUH
/* ══ QWEN3.8-FLASH-NEXT's LAYER SITES, A VERB EACH ═══════════════════════════════════════════════════════════
 * Each verb launches the doors its site's nn words in `lisp/qwen4_exp.lisp` launch, in their order, so the two give the
 * same bits; what a verb removes is the evaluator's work between them — the ranges, the loops, the table reads, ~31,000
 * applies a position over the words (MEASURED node03 2026-10-31, measurements/2026-10-31_nn141_flash_next_node03.md).
 * A matrix is read plain where its record is exact (d = 16) and rotated otherwise, as the program's `mv` reads it.
 * ▶ `contracts/objects/layer.cuh` for the tables and the forms. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../table.cuh"                                  /* the layer's table and the shape table */
#include <string.h>
#include "../../../nn/contracts/objects/deltanet.cuh"    /* the DeltaNet's window and its output gate */

/* A piece of the scratch for `halves` halves, every piece on a 256-byte boundary. */
static inline uint64_t ai_qwen_4__layer__zzprivate_take(uint64_t* next, uint64_t halves) {
    const uint64_t at = *next;
    *next += (2u * halves + 255u) & ~255ull;
    return at;
}

/* The matrix at cell `c` times `plain` (its record exact) or `rot` (quantised, rotated along its input) into `out`. */
static inline void ai_qwen_4__layer__zzprivate_mv(const nn__dispatcher* nn, unsigned int* over, const ai_qwen_4__table* t,
                                                 unsigned c, uint64_t plain, uint64_t rot, uint64_t out, uint64_t rows,
                                                 uint64_t cols) {
    const uint64_t d = t->v[c + 2u];
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)out, (const uint8_t*)(uintptr_t)t->at[c], t->room[c],
                           (const uint8_t*)(uintptr_t)t->at[c + 1u], t->room[c + 1u],
                           (const uint16_t*)(uintptr_t)(d == 16u ? plain : rot), d, rows, cols, over);
}

/* ⭐ SEVERAL MATRICES OVER ONE INPUT AS ONE LAUNCH — nn's groups door, each matrix's answer the one-matrix door's (the door
 *   bench's `own_groups_case`: Flash-Next's DeltaNet and attention maps byte for byte, measurements/2026-11-01_*): the `n`
 *   matrices at cells `c[i]`, their answers at `outs[i]` (each after `outs[0]`, its rows apart), all quantised (4 or 8
 *   bits) over the rotated `rot` — or, where one is not or its record holds fewer rows than it is asked for, each through
 *   `mv` as before. */
static inline void ai_qwen_4__layer__zzprivate_group(const nn__dispatcher* nn, unsigned int* over, const ai_qwen_4__table* t,
                                                    const unsigned* c, const uint64_t* outs, const uint64_t* rows, uint64_t n,
                                                    uint64_t plain, uint64_t rot, uint64_t cols) {
    bool fits = n <= NN__MATRIX_GROUPS__MAX;
    nn__matrix_groups g;
    memset(&g, 0, sizeof g);
    for (uint64_t i = 0u; fits && i < n; ++i) {
        const uint64_t d = t->v[c[i] + 2u], bytes = rows[i] * (cols * d / 8u);
        fits = (d == 4u || d == 8u) && cols % 32u == 0u && outs[i] >= outs[0] && bytes <= t->room[c[i]]
            && 2u * rows[i] <= t->room[c[i] + 1u];
        g.codes[i] = t->at[c[i]]; g.luts[i] = t->at[c[i] + 1u]; g.rows[i] = rows[i]; g.d[i] = d;
        g.out_at[i] = (outs[i] - outs[0]) / 2u;
    }
    if (!fits) {
        for (uint64_t i = 0u; i < n; ++i) ai_qwen_4__layer__zzprivate_mv(nn, over, t, c[i], plain, rot, outs[i], rows[i], cols);
        return;
    }
    g.count = n;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)outs[0], g, (const uint16_t*)(uintptr_t)rot, cols, over);
}

/* The operands every verb opens with: the layer's table (argument `table_at`) and the shape (the last argument). */
static inline uint64_t ai_qwen_4__layer__zzprivate_open(const sys__heap_node* argv, unsigned argc, unsigned table_at,
                                                       ai_qwen_4__table* t, ai_qwen_4__shape* s) {
    if (!sys__heap_node__carries_reference(argv[table_at].dtype)) return SYS__OPCODES__FAULT_TYPE;
    if (!ai_qwen_4__table__zzpackage_read(argv[table_at].args[0], t) || !ai_qwen_4__table__zzpackage_shape(&argv[argc - 1u], s))
        return AI_QWEN_4__LAYER__FAULT_TABLE;
    return 0ull;
}

/* ── `(ai_qwen_4__gated_pre streams table site into inj shape)` -> `into` ─────────────────────────────────────────── */
static sys__heap_node ai_qwen_4__gated_pre__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t sf = 0, sf_room = 0, into = 0, into_room = 0, inj = 0, inj_room = 0;
    const bool injects = argv[4].dtype != SYS__KIND__VALUE_INT;
    if (argv[2].dtype != SYS__KIND__VALUE_INT || !nn__primitives__room(&argv[0], &sf, &sf_room)
     || !nn__primitives__room(&argv[3], &into, &into_room)
     || (injects ? !nn__primitives__room(&argv[4], &inj, &inj_room) : argv[4].args[0] != 0ull))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 1u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], M = s.v[AI_QWEN_4__SH__STREAMS], R = s.v[AI_QWEN_4__SH__RANK], S = M * H;
    const uint64_t c = argv[2].args[0];
    if (c + AI_QWEN_4__SITE__INJ + 2u >= AI_QWEN_4__LT__TABLE || R == 0u || R % AI_QWEN_4__RANK_BLOCK != 0u
     || !ai_qwen_4__table__zzpackage_vector(&t, (unsigned)c, S)
     || !ai_qwen_4__table__zzpackage_matrix(&t, (unsigned)c + AI_QWEN_4__SITE__DOWN)
     || !ai_qwen_4__table__zzpackage_matrix(&t, (unsigned)c + AI_QWEN_4__SITE__UP)
     || (injects && !ai_qwen_4__table__zzpackage_matrix(&t, (unsigned)c + AI_QWEN_4__SITE__INJ)))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS];
    uint64_t next = scratch;
    const uint64_t an = ai_qwen_4__layer__zzprivate_take(&next, S), anr = ai_qwen_4__layer__zzprivate_take(&next, S);
    const uint64_t a1 = ai_qwen_4__layer__zzprivate_take(&next, R);
    const uint64_t a3 = ai_qwen_4__layer__zzprivate_take(&next, R), a3r = ai_qwen_4__layer__zzprivate_take(&next, R);
    const uint64_t gt = ai_qwen_4__layer__zzprivate_take(&next, S), ij = ai_qwen_4__layer__zzprivate_take(&next, M);
    if (4u * S > sf_room || !nn__primitives__fits(H, into_room) || (injects && !nn__primitives__fits(M, inj_room))
     || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    const float eps = s.r[AI_QWEN_4__SH__EPS], mean = (float)(1.0 / (double)M);
    /* each stream normed by its slice of the gain — the M streams as M rows in one launch, row j by slice j, each the bytes
     * the one-row door gives it (nn's `nn__matrix__rmsnorm_fp32_fp16_fp16`) — the mix's down map, silu, the rank rotated as its 256 and its
     * 128 */
    nn->nn__matrix__rmsnorm_fp32_fp16_fp16((uint16_t*)(uintptr_t)an, (const float*)(uintptr_t)sf, (const uint16_t*)(uintptr_t)t.at[c], H, M, M,
                             eps, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)anr, (const uint16_t*)(uintptr_t)an, (const uint16_t*)(uintptr_t)signs, S, over);
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, (unsigned)c + AI_QWEN_4__SITE__DOWN, an, anr, a1, R, S);
    /* the injection map beside it, over the same normed streams (its weights come with the mean below) */
    if (injects) ai_qwen_4__layer__zzprivate_mv(nn, over, &t, (unsigned)c + AI_QWEN_4__SITE__INJ, an, anr, ij, M, S);
    /* the rank: ¼ of the down map, silu, rotated as its 256 and its 128 — nn's `nn__vector__scale_silu_hadamard_rotate`, one launch for the four doors
     * it answers as */
    nn->nn__vector__scale_silu_hadamard_rotate((uint16_t*)(uintptr_t)a3r, (uint16_t*)(uintptr_t)a3, (const uint16_t*)(uintptr_t)a1,
                      (const uint16_t*)(uintptr_t)signs, R, mean, over);
    /* the up map; its sigmoid times the normed streams, their mean, and the four injection weights 2·σ(¼·W·n) — nn's
     * `nn__vector__gate_sigmoid_mean`, one launch for the eight doors it answers as */
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, (unsigned)c + AI_QWEN_4__SITE__UP, a3, a3r, gt, S, R);
    nn->nn__vector__gate_sigmoid_mean((uint16_t*)(uintptr_t)into, injects ? (uint16_t*)(uintptr_t)inj : (uint16_t*)0, (const uint16_t*)(uintptr_t)gt,
                      (const uint16_t*)(uintptr_t)an, injects ? (const uint16_t*)(uintptr_t)ij : (const uint16_t*)0, H, M, mean, over);
    return nn_abi__answer__operand(&argv[3]);
}

/* ── QSA's indexer: a block's key, and a query's choice ──────────────────────────────────────────────────────────────
 * The block `b` of RATIO positions whose keys `ik` holds (ID halves a position) pooled into `ip`'s row `b`: their mean
 * (nn's `nn__vector__attention_index_pool` with every gate and position weight 0), normed by IKN, roped on its first ROT at the block's first
 * position — `nb` blocks from `b` at once, their angles a launch each into `csb` (ROT floats a block). `zeros` is
 * RATIO·ID·nb halves of scratch, `pn` ID·nb. */
static inline void ai_qwen_4__layer__zzprivate_pool(const nn__dispatcher* nn, unsigned int* over, const ai_qwen_4__table* t,
                                                    const ai_qwen_4__shape* s, uint64_t ik, uint64_t ip, uint64_t b, uint64_t nb,
                                                    uint64_t zeros, uint64_t pn, uint64_t csb) {
    const uint64_t ID = s->v[AI_QWEN_4__SH__ID], RATIO = s->v[AI_QWEN_4__SH__RATIO], ROT = s->v[AI_QWEN_4__SH__ROT];
    const float theta = (float)s->v[AI_QWEN_4__SH__THETA], eps = s->r[AI_QWEN_4__SH__EPS];
    nn->nn__vector__zero((uint16_t*)(uintptr_t)zeros, RATIO * ID * nb);
    nn->nn__vector__attention_index_pool((uint16_t*)(uintptr_t)(ip + 2u * b * ID), (const uint16_t*)(uintptr_t)(ik + 2u * b * RATIO * ID),
                      (const uint16_t*)(uintptr_t)zeros, (const uint16_t*)(uintptr_t)zeros, 0u, nb, ID, RATIO, over);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)pn, (const uint16_t*)(uintptr_t)(ip + 2u * b * ID),
                        (const uint16_t*)(uintptr_t)t->at[AI_QWEN_4__LT__IKN], ID, nb, ID, ID, eps, over);
    for (uint64_t j = 0u; j < nb; ++j)
        nn->nn__vector__rope_angles((float*)(uintptr_t)(csb + 4u * j * ROT), (b + j) * RATIO, theta, ROT);
    nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)(ip + 2u * b * ID), (const uint16_t*)(uintptr_t)pn, (const float*)(uintptr_t)csb,
                     nb, 1u, ID, ID, ROT, over);
}

/* The positions query `iq` (IH heads of ID, normed and roped) attends at position `pos` past every block's being chosen:
 * the scores of its `(pos + 1) / RATIO` finished blocks into `sc` — Σ_h relu(q_h · k)/√ID, through `nn__vector__attention_index_scores`
 * with every head's weight 1, which halves every score alike and so chooses the same — the best BUDGET / RATIO of them
 * and the unfinished block's positions into `idx` in position order, their keys and values gathered into `kg` and `vg`.
 * Answers how many. */
static inline uint64_t ai_qwen_4__layer__zzprivate_choose(const nn__dispatcher* nn, const ai_qwen_4__shape* s, uint64_t iq,
                                                          uint64_t ip, uint64_t kc, uint64_t vc, uint64_t pos, uint64_t sc,
                                                          uint64_t idx, uint64_t cnt, uint64_t kg, uint64_t vg) {
    const uint64_t IH = s->v[AI_QWEN_4__SH__IH], ID = s->v[AI_QWEN_4__SH__ID], RATIO = s->v[AI_QWEN_4__SH__RATIO];
    const uint64_t best = s->v[AI_QWEN_4__SH__BUDGET] / RATIO, KVW = s->v[AI_QWEN_4__SH__KVH] * s->v[AI_QWEN_4__SH__AD];
    const uint64_t blocks = (pos + 1u) / RATIO, tail = pos + 1u - blocks * RATIO, count = best * RATIO + tail;
    nn->nn__vector__attention_index_scores((float*)(uintptr_t)sc, (const uint16_t*)(uintptr_t)iq, (const uint16_t*)(uintptr_t)s->at[AI_QWEN_4__SH__ONES],
                        (const uint16_t*)(uintptr_t)ip, IH, ID, blocks, 1.0f / sqrtf((float)ID));
    nn->nn__vector__attention_index_select((uint32_t*)(uintptr_t)idx, (uint32_t*)(uintptr_t)cnt, (const float*)(uintptr_t)sc, blocks, best, RATIO,
                        blocks * RATIO, tail);
    nn->nn__vector__attention_index_gather((uint16_t*)(uintptr_t)kg, (const uint16_t*)(uintptr_t)kc, (const uint32_t*)(uintptr_t)idx, count, KVW);
    nn->nn__vector__attention_index_gather((uint16_t*)(uintptr_t)vg, (const uint16_t*)(uintptr_t)vc, (const uint32_t*)(uintptr_t)idx, count, KVW);
    return count;
}

/* Whether position `pos`'s query chooses among its blocks: past BUDGET / RATIO finished blocks, every one is not chosen. */
static inline bool ai_qwen_4__layer__zzprivate_sparse(const ai_qwen_4__shape* s, uint64_t pos) {
    return (pos + 1u) / s->v[AI_QWEN_4__SH__RATIO] > s->v[AI_QWEN_4__SH__BUDGET] / s->v[AI_QWEN_4__SH__RATIO];
}

/* ── `(ai_qwen_4__attention m table kc vc ik ip pos y shape)` -> `y` ──────────────────────────────────────────────── */
static sys__heap_node ai_qwen_4__attention__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 9u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t m = 0, m_room = 0, kc = 0, kc_room = 0, vc = 0, vc_room = 0, ik = 0, ik_room = 0, ip = 0, ip_room = 0, y = 0, y_room = 0;
    if (argv[6].dtype != SYS__KIND__VALUE_INT || !nn__primitives__room(&argv[0], &m, &m_room)
     || !nn__primitives__room(&argv[2], &kc, &kc_room) || !nn__primitives__room(&argv[3], &vc, &vc_room)
     || !nn__primitives__room(&argv[4], &ik, &ik_room) || !nn__primitives__room(&argv[5], &ip, &ip_room)
     || !nn__primitives__room(&argv[7], &y, &y_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 1u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], QH = s.v[AI_QWEN_4__SH__QH], KVH = s.v[AI_QWEN_4__SH__KVH];
    const uint64_t AD = s.v[AI_QWEN_4__SH__AD], ROT = s.v[AI_QWEN_4__SH__ROT], QW = QH * AD, KVW = KVH * AD;
    const uint64_t IH = s.v[AI_QWEN_4__SH__IH], ID = s.v[AI_QWEN_4__SH__ID], RATIO = s.v[AI_QWEN_4__SH__RATIO];
    const uint64_t IW = IH * ID + ID, PICK = (s.v[AI_QWEN_4__SH__BUDGET] / RATIO) * RATIO + RATIO - 1u;
    const uint64_t pos = argv[6].args[0], length = pos + 1u, blocks = length / RATIO;
    const bool sparse = ai_qwen_4__layer__zzprivate_sparse(&s, pos);
    if (QH % KVH != 0u || ROT > AD || ROT > ID || ROT % 2u != 0u || pos >= (1ull << 24)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__Q) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__K)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__V) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__O)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__QN, AD) || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__KN, AD)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__IX) || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__IQN, ID)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__IKN, ID))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS], cs = s.at[AI_QWEN_4__SH__CS];
    const uint64_t scores = s.at[AI_QWEN_4__SH__SCORES];
    uint64_t next = scratch;
    const uint64_t mr = ai_qwen_4__layer__zzprivate_take(&next, H), qg = ai_qwen_4__layer__zzprivate_take(&next, 2u * QW);
    const uint64_t kk = ai_qwen_4__layer__zzprivate_take(&next, KVW), vv = ai_qwen_4__layer__zzprivate_take(&next, KVW);
    const uint64_t qb = ai_qwen_4__layer__zzprivate_take(&next, QW), gsig = ai_qwen_4__layer__zzprivate_take(&next, QW);
    const uint64_t ao = ai_qwen_4__layer__zzprivate_take(&next, QW), aog = ai_qwen_4__layer__zzprivate_take(&next, QW);
    const uint64_t aogr = ai_qwen_4__layer__zzprivate_take(&next, QW), sg = ai_qwen_4__layer__zzprivate_take(&next, 2u * QW);
    /* the indexer's: its map, its query normed, a block's mean normed, zeros for the pool, the block's angles; the scores of
     * every finished block, the chosen positions and their count, their keys and values */
    const uint64_t ixo = ai_qwen_4__layer__zzprivate_take(&next, IW), iq = ai_qwen_4__layer__zzprivate_take(&next, IH * ID);
    const uint64_t pn = ai_qwen_4__layer__zzprivate_take(&next, ID), zeros = ai_qwen_4__layer__zzprivate_take(&next, RATIO * ID);
    const uint64_t csb = ai_qwen_4__layer__zzprivate_take(&next, 2u * ROT);
    const uint64_t sc = ai_qwen_4__layer__zzprivate_take(&next, sparse ? 2u * blocks : 0u);
    const uint64_t idx = ai_qwen_4__layer__zzprivate_take(&next, 2u * PICK), cnt = ai_qwen_4__layer__zzprivate_take(&next, 2u);
    const uint64_t kg = ai_qwen_4__layer__zzprivate_take(&next, sparse ? PICK * KVW : 0u);
    const uint64_t vg = ai_qwen_4__layer__zzprivate_take(&next, sparse ? PICK * KVW : 0u);
    const uint64_t attended = sparse ? (s.v[AI_QWEN_4__SH__BUDGET] / RATIO) * RATIO + (length - blocks * RATIO) : length;
    if (!nn__primitives__fits(H, m_room) || !nn__primitives__fits(H, y_room) || !nn__primitives__fits(length * KVW, kc_room)
     || !nn__primitives__fits(length * KVW, vc_room) || !nn__primitives__fits(length * ID, ik_room)
     || !nn__primitives__fits(blocks * ID, ip_room) || !nn__primitives__fits(2u * QH * attended, s.room[AI_QWEN_4__SH__SCORES])
     || !nn__primitives__fits(2u * ROT, s.room[AI_QWEN_4__SH__CS]) || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    const float eps = s.r[AI_QWEN_4__SH__EPS];
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)mr, (const uint16_t*)(uintptr_t)m, (const uint16_t*)(uintptr_t)signs, H, over);
    const unsigned in_c[3] = { AI_QWEN_4__LT__Q, AI_QWEN_4__LT__K, AI_QWEN_4__LT__V };
    const uint64_t in_out[3] = { qg, kk, vv }, in_rows[3] = { 2u * QW, KVW, KVW };
    ai_qwen_4__layer__zzprivate_group(nn, over, &t, in_c, in_out, in_rows, 3u, m, mr, H);
    /* every query head — its q then its gate, AD halves each — normed and roped on its first ROT in one launch each, the
     * sigmoid over q and gate alike and the gates' halves gathered: a head's arithmetic is the one-head doors' (a row of
     * `nn__matrix__rmsnorm_fp16_fp16_fp16` is `rmsnorm`, a head of `nn__matrix__rotate_halves` is `rope`), 6 launches where a head at a time took 76 */
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)qb, (const uint16_t*)(uintptr_t)qg, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__QN],
                        AD, QH, 2u * AD, AD, eps, over);
    nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)qb, (const uint16_t*)(uintptr_t)qb, (const float*)(uintptr_t)cs, 1u, QH, AD, QW, ROT, over);
    nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)sg, (const uint16_t*)(uintptr_t)qg, 2u * QW, over);
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)gsig, AD, (const uint16_t*)(uintptr_t)(sg + 2u * AD), 2u * AD, AD, QH);
    /* every key head normed and roped into the cache's row for `pos`, the values beside them */
    const uint64_t k = kc + 2u * pos * KVW;
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)k, (const uint16_t*)(uintptr_t)kk, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__KN],
                        AD, KVH, AD, AD, eps, over);
    nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)k, (const uint16_t*)(uintptr_t)k, (const float*)(uintptr_t)cs, 1u, KVH, AD, KVW, ROT, over);
    nn->nn__vector__copy((uint16_t*)(uintptr_t)(vc + 2u * pos * KVW), (const uint16_t*)(uintptr_t)vv, KVW);
    /* the indexer: its map of `m`, its key into `ik`'s row, and the block `pos` ends pooled into `ip` */
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, AI_QWEN_4__LT__IX, m, mr, ixo, IW, H);
    nn->nn__vector__copy((uint16_t*)(uintptr_t)(ik + 2u * pos * ID), (const uint16_t*)(uintptr_t)(ixo + 2u * IH * ID), ID);
    if (length % RATIO == 0u)
        ai_qwen_4__layer__zzprivate_pool(nn, over, &t, &s, ik, ip, blocks - 1u, 1u, zeros, pn, csb);
    if (!sparse) {
        /* every position 0 … pos, as nn's `decode` attends them */
        nn->nn__vector__attention_scores((float*)(uintptr_t)scores, (const uint16_t*)(uintptr_t)qb, (const uint16_t*)(uintptr_t)kc, QH, KVH, AD, length);
        nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)ao, (const float*)(uintptr_t)scores, (const uint16_t*)(uintptr_t)vc, QH, KVH, AD, length, over);
    } else {
        /* the indexer's query heads normed and roped as the query's, then the positions it chooses, attended */
        nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)iq, (const uint16_t*)(uintptr_t)ixo, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__IQN],
                            ID, IH, ID, ID, eps, over);
        nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)iq, (const uint16_t*)(uintptr_t)iq, (const float*)(uintptr_t)cs, 1u, IH, ID, IH * ID, ROT, over);
        const uint64_t n = ai_qwen_4__layer__zzprivate_choose(nn, &s, iq, ip, kc, vc, pos, sc, idx, cnt, kg, vg);
        nn->nn__vector__attention_scores((float*)(uintptr_t)scores, (const uint16_t*)(uintptr_t)qb, (const uint16_t*)(uintptr_t)kg, QH, KVH, AD, n);
        nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)ao, (const float*)(uintptr_t)scores, (const uint16_t*)(uintptr_t)vg, QH, KVH, AD, n, over);
    }
    nn->nn__vector__pointwise_multiply_fp16_fp16_fp16((uint16_t*)(uintptr_t)aog, (const uint16_t*)(uintptr_t)ao, (const uint16_t*)(uintptr_t)gsig, QW, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)aogr, (const uint16_t*)(uintptr_t)aog, (const uint16_t*)(uintptr_t)signs, QW, over);
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, AI_QWEN_4__LT__O, aog, aogr, y, H, QW);
    return nn_abi__answer__operand(&argv[7]);
}

/* ── `(ai_qwen_4__deltanet m table s32 cwin y shape)` -> `y` ──────────────────────────────────────────────────────── */
static sys__heap_node ai_qwen_4__deltanet__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t m = 0, m_room = 0, s32 = 0, s32_room = 0, cwin = 0, cwin_room = 0, y = 0, y_room = 0;
    if (!nn__primitives__room(&argv[0], &m, &m_room) || !nn__primitives__room(&argv[2], &s32, &s32_room)
     || !nn__primitives__room(&argv[3], &cwin, &cwin_room) || !nn__primitives__room(&argv[4], &y, &y_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 1u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], KH = s.v[AI_QWEN_4__SH__KH], VH = s.v[AI_QWEN_4__SH__VH];
    const uint64_t LD = s.v[AI_QWEN_4__SH__LD], VAL = VH * LD, CH = 2u * KH * LD + VAL;
    if (VH % KH != 0u || LD > 4096u
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__QKV) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__Z)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__A) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__B)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__OUT)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__CONV, CH * NN__DELTANET__CONV_TAPS)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__ALOG, VH) || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__DTB, VH)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__GNORM, LD))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS];
    uint64_t next = scratch;
    const uint64_t mr = ai_qwen_4__layer__zzprivate_take(&next, H), mixed = ai_qwen_4__layer__zzprivate_take(&next, CH);
    const uint64_t z = ai_qwen_4__layer__zzprivate_take(&next, VAL), av = ai_qwen_4__layer__zzprivate_take(&next, VH);
    const uint64_t bv = ai_qwen_4__layer__zzprivate_take(&next, VH), beta = ai_qwen_4__layer__zzprivate_take(&next, VH);
    const uint64_t gb = ai_qwen_4__layer__zzprivate_take(&next, VH), conved = ai_qwen_4__layer__zzprivate_take(&next, CH);
    const uint64_t core = ai_qwen_4__layer__zzprivate_take(&next, VAL), crot = ai_qwen_4__layer__zzprivate_take(&next, VAL);
    if (!nn__primitives__fits(H, m_room) || !nn__primitives__fits(H, y_room) || 4u * VH * LD * LD > s32_room
     || !nn__primitives__fits(CH * NN__DELTANET__CONV_WINDOW, cwin_room) || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)mr, (const uint16_t*)(uintptr_t)m, (const uint16_t*)(uintptr_t)signs, H, over);
    /* the four input maps over the one rotated input, one launch */
    const unsigned in_c[4] = { AI_QWEN_4__LT__QKV, AI_QWEN_4__LT__Z, AI_QWEN_4__LT__A, AI_QWEN_4__LT__B };
    const uint64_t in_out[4] = { mixed, z, av, bv }, in_rows[4] = { CH, VAL, VH, VH };
    ai_qwen_4__layer__zzprivate_group(nn, over, &t, in_c, in_out, in_rows, 4u, m, mr, H);
    /* β = σ(b), g = −exp(A_log)·softplus(a + dt_bias) — nn's `nn__matrix__deltanet_gates` at one row, the six doors' bytes (the door
     * bench's `gates_case`) */
    nn->nn__matrix__deltanet_gates((uint16_t*)(uintptr_t)beta, (uint16_t*)(uintptr_t)gb, (const uint16_t*)(uintptr_t)av,
                               (const uint16_t*)(uintptr_t)bv, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__ALOG],
                               (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__DTB], VH, 1u, over);
    /* the short conv, then every head's step in one launch, its output gated by σ(z) */
    nn->nn__deltanet__conv_step((uint16_t*)(uintptr_t)conved, (uint16_t*)(uintptr_t)cwin, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__CONV],
                              (const uint16_t*)(uintptr_t)mixed, CH, over);
    nn->nn__matrix__delta_update_readout_rmsnorm_gate((float*)(uintptr_t)s32, (const uint16_t*)(uintptr_t)conved, (const uint16_t*)(uintptr_t)z,
                               (const uint16_t*)(uintptr_t)beta, (const uint16_t*)(uintptr_t)gb,
                               (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__GNORM], (uint16_t*)(uintptr_t)core, KH, VH, LD, 1u,
                               (unsigned int)NN__DELTANET__GATE_SIGMOID, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)crot, (const uint16_t*)(uintptr_t)core, (const uint16_t*)(uintptr_t)signs, VAL, over);
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, AI_QWEN_4__LT__OUT, core, crot, y, H, VAL);
    return nn_abi__answer__operand(&argv[4]);
}

/* ── `(ai_qwen_4__shared x xr table out shape)` -> `out` ──────────────────────────────────────────────────────────── */
static sys__heap_node ai_qwen_4__shared__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t x = 0, x_room = 0, xr = 0, xr_room = 0, out = 0, out_room = 0;
    if (!nn__primitives__room(&argv[0], &x, &x_room) || !nn__primitives__room(&argv[1], &xr, &xr_room)
     || !nn__primitives__room(&argv[3], &out, &out_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 2u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], I = s.v[AI_QWEN_4__SH__INTER];
    if (!ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__SG) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__SU)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__SD) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__SEG))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS];
    uint64_t next = scratch;
    const uint64_t sgo = ai_qwen_4__layer__zzprivate_take(&next, I), suo = ai_qwen_4__layer__zzprivate_take(&next, I);
    const uint64_t sact = ai_qwen_4__layer__zzprivate_take(&next, I), sactr = ai_qwen_4__layer__zzprivate_take(&next, I);
    const uint64_t sdo = ai_qwen_4__layer__zzprivate_take(&next, H), segv = ai_qwen_4__layer__zzprivate_take(&next, 1u);
    const uint64_t segs = ai_qwen_4__layer__zzprivate_take(&next, 1u);
    if (!nn__primitives__fits(H, x_room) || !nn__primitives__fits(H, xr_room) || !nn__primitives__fits(H, out_room)
     || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, AI_QWEN_4__LT__SG, x, xr, sgo, I, H);
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, AI_QWEN_4__LT__SU, x, xr, suo, I, H);
    nn->nn__vector__silu_multiply((uint16_t*)(uintptr_t)sact, (const uint16_t*)(uintptr_t)sgo, (const uint16_t*)(uintptr_t)suo, I, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)sactr, (const uint16_t*)(uintptr_t)sact, (const uint16_t*)(uintptr_t)signs, I, over);
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, AI_QWEN_4__LT__SD, sact, sactr, sdo, H, I);
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, AI_QWEN_4__LT__SEG, x, xr, segv, 1u, H);
    nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)segs, (const uint16_t*)(uintptr_t)segv, 1u, over);
    nn->nn__vector__scale_by_element_fp16_fp16_fp16((uint16_t*)(uintptr_t)out, (const uint16_t*)(uintptr_t)sdo, (const uint16_t*)(uintptr_t)segs, 0u, H, over);
    return nn_abi__answer__operand(&argv[3]);
}

/* ══ ⭐ A PROMPT'S CHUNK, ITS ROWS AT ONCE ═════════════════════════════════════════════════════════════════════
 * The sites over `n` rows of a chunk, a row a position: each matrix one GEMM over every row (nn's `nn__expert__rows`, the rows a
 * pair names), the recurrence and the attention walking the rows in order inside their launches, the streams' norms and
 * mixes — fp32, a row's own — a launch a row. ▶ `contracts/objects/layer.cuh`. The pairs `(r, r)` are written on the
 * worker into the front of the scratch, queued like the launches. */

/* `n`, the chunk's rows: an integer from 1 to the rows' shape's ROWS. */
static inline bool ai_qwen_4__rows__zzprivate_n(const sys__heap_node* cell, const ai_qwen_4__shape* s, uint64_t* n) {
    if (cell->dtype != SYS__KIND__VALUE_INT || cell->args[0] == 0u || cell->args[0] > s->v[AI_QWEN_4__SH__ROWS]) return false;
    *n = cell->args[0];
    return true;
}

/* The matrix at cell `c` over `n` rows of `plain` (its record exact) or `rot` (rotated), the rows `pairs` names. */
static inline void ai_qwen_4__rows__zzprivate_gemm(const nn__dispatcher* nn, unsigned int* over, const ai_qwen_4__table* t, unsigned c,
                                                   uint64_t plain, uint64_t rot, uint64_t out, uint64_t pairs, uint64_t n,
                                                   uint64_t rows, uint64_t cols) {
    const uint64_t d = t->v[c + 2u];
    nn->nn__expert__rows((uint16_t*)(uintptr_t)out, (const uint8_t*)(uintptr_t)t->at[c], t->room[c],
                       (const uint8_t*)(uintptr_t)t->at[c + 1u], t->room[c + 1u],
                       (const uint16_t*)(uintptr_t)(d == 16u ? plain : rot), (const uint32_t*)(uintptr_t)pairs, n, d, rows, cols, over);
}

/* ── `(ai_qwen_4__gated_pre_rows streams table site into inj n shape)` -> `into` ─────────────────────────────────── */
static sys__heap_node ai_qwen_4__gated_pre_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t sf = 0, sf_room = 0, into = 0, into_room = 0, inj = 0, inj_room = 0;
    const bool injects = argv[4].dtype != SYS__KIND__VALUE_INT;
    if (argv[2].dtype != SYS__KIND__VALUE_INT || !nn__primitives__room(&argv[0], &sf, &sf_room)
     || !nn__primitives__room(&argv[3], &into, &into_room)
     || (injects ? !nn__primitives__room(&argv[4], &inj, &inj_room) : argv[4].args[0] != 0ull))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    uint64_t n = 0u;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 1u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!ai_qwen_4__rows__zzprivate_n(&argv[5], &s, &n)) return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], M = s.v[AI_QWEN_4__SH__STREAMS], R = s.v[AI_QWEN_4__SH__RANK], S = M * H;
    const uint64_t c = argv[2].args[0];
    if (c + AI_QWEN_4__SITE__INJ + 2u >= AI_QWEN_4__LT__TABLE || R == 0u || R % AI_QWEN_4__RANK_BLOCK != 0u
     || !ai_qwen_4__table__zzpackage_vector(&t, (unsigned)c, S)
     || !ai_qwen_4__table__zzpackage_matrix(&t, (unsigned)c + AI_QWEN_4__SITE__DOWN)
     || !ai_qwen_4__table__zzpackage_matrix(&t, (unsigned)c + AI_QWEN_4__SITE__UP)
     || (injects && !ai_qwen_4__table__zzpackage_matrix(&t, (unsigned)c + AI_QWEN_4__SITE__INJ)))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS];
    uint64_t next = scratch;
    const uint64_t pairs = ai_qwen_4__layer__zzprivate_take(&next, 4u * n);
    const uint64_t an = ai_qwen_4__layer__zzprivate_take(&next, n * S), anr = ai_qwen_4__layer__zzprivate_take(&next, n * S);
    const uint64_t a1 = ai_qwen_4__layer__zzprivate_take(&next, n * R), a2 = ai_qwen_4__layer__zzprivate_take(&next, n * R);
    const uint64_t a3 = ai_qwen_4__layer__zzprivate_take(&next, n * R), a3r = ai_qwen_4__layer__zzprivate_take(&next, n * R);
    const uint64_t gt = ai_qwen_4__layer__zzprivate_take(&next, n * S), gs = ai_qwen_4__layer__zzprivate_take(&next, n * S);
    const uint64_t gn = ai_qwen_4__layer__zzprivate_take(&next, n * S), parts = ai_qwen_4__layer__zzprivate_take(&next, M * n * H);
    const uint64_t sum_a = ai_qwen_4__layer__zzprivate_take(&next, n * H), sum_b = ai_qwen_4__layer__zzprivate_take(&next, n * H);
    const uint64_t ij = ai_qwen_4__layer__zzprivate_take(&next, n * M), ij2 = ai_qwen_4__layer__zzprivate_take(&next, n * M);
    const uint64_t ij3 = ai_qwen_4__layer__zzprivate_take(&next, n * M);
    if (4u * n * S > sf_room || !nn__primitives__fits(n * H, into_room) || (injects && !nn__primitives__fits(n * M, inj_room))
     || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    const float eps = s.r[AI_QWEN_4__SH__EPS], mean = (float)(1.0 / (double)M);
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)pairs, n, 1u, 0u, 1u, 0u);
    /* each row's every stream normed by its slice of the gain — the streams fp32, n·M rows of H in one launch, row k by the
     * gain's slice k mod M, each the bytes the one-row door gives it (nn's `nn__matrix__rmsnorm_fp32_fp16_fp16`) */
    nn->nn__matrix__rmsnorm_fp32_fp16_fp16((uint16_t*)(uintptr_t)an, (const float*)(uintptr_t)sf, (const uint16_t*)(uintptr_t)t.at[c], H, n * M, M,
                             eps, over);
    /* the mix's down map over every row, silu, the rank rotated a row at a time as its 256 and its 128, the up map */
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)anr, (const uint16_t*)(uintptr_t)an, (const uint16_t*)(uintptr_t)signs, n * S, over);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, (unsigned)c + AI_QWEN_4__SITE__DOWN, an, anr, a1, pairs, n, R, S);
    nn->nn__vector__scale_fp16_fp16((uint16_t*)(uintptr_t)a2, (const uint16_t*)(uintptr_t)a1, n * R, mean, over);
    nn->nn__vector__silu((uint16_t*)(uintptr_t)a3, (const uint16_t*)(uintptr_t)a2, n * R, over);
    nn->nn__matrix__hadamard_ladder((uint16_t*)(uintptr_t)a3r, (const uint16_t*)(uintptr_t)a3, (const uint16_t*)(uintptr_t)signs, R, n, over);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, (unsigned)c + AI_QWEN_4__SITE__UP, a3, a3r, gt, pairs, n, S, R);
    nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)gs, (const uint16_t*)(uintptr_t)gt, n * S, over);
    nn->nn__vector__pointwise_multiply_fp16_fp16_fp16((uint16_t*)(uintptr_t)gn, (const uint16_t*)(uintptr_t)gs, (const uint16_t*)(uintptr_t)an, n * S, over);
    /* the mean over the streams: each stream's rows gathered, summed in the streams' order, scaled */
    for (uint64_t j = 0u; j < M; ++j)
        nn->nn__matrix__copy((uint16_t*)(uintptr_t)(parts + 2u * j * n * H), H, (const uint16_t*)(uintptr_t)(gn + 2u * j * H), S, H, n);
    uint64_t acc = parts;
    for (uint64_t j = 1u; j < M; ++j) {
        const uint64_t to = (j % 2u) ? sum_a : sum_b;
        nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)to, (const uint16_t*)(uintptr_t)acc, (const uint16_t*)(uintptr_t)(parts + 2u * j * n * H), n * H, over);
        acc = to;
    }
    nn->nn__vector__scale_fp16_fp16((uint16_t*)(uintptr_t)into, (const uint16_t*)(uintptr_t)acc, n * H, mean, over);
    if (injects) {
        ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, (unsigned)c + AI_QWEN_4__SITE__INJ, an, anr, ij, pairs, n, M, S);
        nn->nn__vector__scale_fp16_fp16((uint16_t*)(uintptr_t)ij2, (const uint16_t*)(uintptr_t)ij, n * M, mean, over);
        nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)ij3, (const uint16_t*)(uintptr_t)ij2, n * M, over);
        nn->nn__vector__scale_fp16_fp16((uint16_t*)(uintptr_t)inj, (const uint16_t*)(uintptr_t)ij3, n * M, 2.0f, over);
    }
    return nn_abi__answer__operand(&argv[3]);
}

/* ── `(ai_qwen_4__inject_rows streams y inj n shape)` -> `streams` ─────────────────────────────────────────────────── */
static sys__heap_node ai_qwen_4__inject_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t sf = 0, sf_room = 0, y = 0, y_room = 0, inj = 0, inj_room = 0;
    if (!nn__primitives__room(&argv[0], &sf, &sf_room) || !nn__primitives__room(&argv[1], &y, &y_room)
     || !nn__primitives__room(&argv[2], &inj, &inj_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__shape s;
    uint64_t n = 0u;
    if (!ai_qwen_4__table__zzpackage_shape(&argv[4], &s) || !ai_qwen_4__rows__zzprivate_n(&argv[3], &s, &n))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], M = s.v[AI_QWEN_4__SH__STREAMS], S = M * H, mf = 2u * M + M * M;
    const uint64_t mix = s.at[AI_QWEN_4__SH__MIX], scratch = s.at[AI_QWEN_4__SH__SCRATCH];
    uint64_t next = scratch;
    const uint64_t post = ai_qwen_4__layer__zzprivate_take(&next, 2u * n * M);       /* every row's injection weights, floats */
    if (4u * n * S > sf_room || !nn__primitives__fits(n * H, y_room) || !nn__primitives__fits(n * M, inj_room)
     || 4u * mf > s.room[AI_QWEN_4__SH__MIX] || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    /* every row: no pre, its injection weights as post, the identity as comb (the first mix's, the boot's) — stream j +=
     * inj_j · y, every row at once (NN-234), each element a row at a time's to the bit */
    nn->nn__vector__convert_fp16_fp32((float*)(uintptr_t)post, (const uint16_t*)(uintptr_t)inj, n * M);
    nn->nn__matrix__attention_hyper_connection_post_fp32((float*)(uintptr_t)sf, (const float*)(uintptr_t)sf, (const uint16_t*)(uintptr_t)y,
                                (const float*)(uintptr_t)post, M, (const float*)(uintptr_t)(mix + 4u * 2u * M), 0u, H, M, n);
    return nn_abi__answer__operand(&argv[0]);
}

/* ── `(ai_qwen_4__deltanet_rows m table s32 cwin y n shape)` -> `y` ───────────────────────────────────────────────── */
static sys__heap_node ai_qwen_4__deltanet_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t m = 0, m_room = 0, s32 = 0, s32_room = 0, cwin = 0, cwin_room = 0, y = 0, y_room = 0;
    if (!nn__primitives__room(&argv[0], &m, &m_room) || !nn__primitives__room(&argv[2], &s32, &s32_room)
     || !nn__primitives__room(&argv[3], &cwin, &cwin_room) || !nn__primitives__room(&argv[4], &y, &y_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    uint64_t n = 0u;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 1u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!ai_qwen_4__rows__zzprivate_n(&argv[5], &s, &n)) return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], KH = s.v[AI_QWEN_4__SH__KH], VH = s.v[AI_QWEN_4__SH__VH];
    const uint64_t LD = s.v[AI_QWEN_4__SH__LD], VAL = VH * LD, CH = 2u * KH * LD + VAL;
    if (VH % KH != 0u || LD > 4096u
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__QKV) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__Z)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__A) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__B)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__OUT)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__CONV, CH * NN__DELTANET__CONV_TAPS)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__ALOG, VH) || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__DTB, VH)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__GNORM, LD))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS];
    uint64_t next = scratch;
    const uint64_t pairs = ai_qwen_4__layer__zzprivate_take(&next, 4u * n);
    const uint64_t mr = ai_qwen_4__layer__zzprivate_take(&next, n * H), mixed = ai_qwen_4__layer__zzprivate_take(&next, n * CH);
    const uint64_t z = ai_qwen_4__layer__zzprivate_take(&next, n * VAL), av = ai_qwen_4__layer__zzprivate_take(&next, n * VH);
    const uint64_t bv = ai_qwen_4__layer__zzprivate_take(&next, n * VH), beta = ai_qwen_4__layer__zzprivate_take(&next, n * VH);
    const uint64_t g = ai_qwen_4__layer__zzprivate_take(&next, n * VH), conved = ai_qwen_4__layer__zzprivate_take(&next, n * CH);
    const uint64_t core = ai_qwen_4__layer__zzprivate_take(&next, n * VAL), crot = ai_qwen_4__layer__zzprivate_take(&next, n * VAL);
    if (!nn__primitives__fits(n * H, m_room) || !nn__primitives__fits(n * H, y_room) || 4u * VH * LD * LD > s32_room
     || !nn__primitives__fits(CH * NN__DELTANET__CONV_WINDOW, cwin_room) || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)pairs, n, 1u, 0u, 1u, 0u);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)mr, (const uint16_t*)(uintptr_t)m, (const uint16_t*)(uintptr_t)signs, n * H, over);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__QKV, m, mr, mixed, pairs, n, CH, H);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__Z, m, mr, z, pairs, n, VAL, H);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__A, m, mr, av, pairs, n, VH, H);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__B, m, mr, bv, pairs, n, VH, H);
    /* β = σ(b), g = −exp(A_log)·softplus(a + dt_bias), every row; the conv and every head's step walking the rows */
    nn->nn__matrix__deltanet_gates((uint16_t*)(uintptr_t)beta, (uint16_t*)(uintptr_t)g, (const uint16_t*)(uintptr_t)av,
                               (const uint16_t*)(uintptr_t)bv, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__ALOG],
                               (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__DTB], VH, n, over);
    nn->nn__deltanet__conv_step_rows((uint16_t*)(uintptr_t)conved, (uint16_t*)(uintptr_t)cwin, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__CONV],
                               (const uint16_t*)(uintptr_t)mixed, CH, n, over);
    nn->nn__matrix__delta_update_readout_rmsnorm_gate((float*)(uintptr_t)s32, (const uint16_t*)(uintptr_t)conved, (const uint16_t*)(uintptr_t)z,
                               (const uint16_t*)(uintptr_t)beta, (const uint16_t*)(uintptr_t)g,
                               (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__GNORM], (uint16_t*)(uintptr_t)core, KH, VH, LD, n,
                               (unsigned int)NN__DELTANET__GATE_SIGMOID, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)crot, (const uint16_t*)(uintptr_t)core, (const uint16_t*)(uintptr_t)signs, n * VAL, over);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__OUT, core, crot, y, pairs, n, H, VAL);
    return nn_abi__answer__operand(&argv[4]);
}

/* ── `(ai_qwen_4__attention_rows m table kc vc ik ip first n y shape)` -> `y` ───────────────────────────────────────── */
static sys__heap_node ai_qwen_4__attention_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 10u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t m = 0, m_room = 0, kc = 0, kc_room = 0, vc = 0, vc_room = 0, ik = 0, ik_room = 0, ip = 0, ip_room = 0, y = 0, y_room = 0;
    if (argv[6].dtype != SYS__KIND__VALUE_INT || !nn__primitives__room(&argv[0], &m, &m_room)
     || !nn__primitives__room(&argv[2], &kc, &kc_room) || !nn__primitives__room(&argv[3], &vc, &vc_room)
     || !nn__primitives__room(&argv[4], &ik, &ik_room) || !nn__primitives__room(&argv[5], &ip, &ip_room)
     || !nn__primitives__room(&argv[8], &y, &y_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    uint64_t n = 0u;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 1u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!ai_qwen_4__rows__zzprivate_n(&argv[7], &s, &n)) return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], QH = s.v[AI_QWEN_4__SH__QH], KVH = s.v[AI_QWEN_4__SH__KVH];
    const uint64_t AD = s.v[AI_QWEN_4__SH__AD], ROT = s.v[AI_QWEN_4__SH__ROT], QW = QH * AD, KVW = KVH * AD;
    const uint64_t IH = s.v[AI_QWEN_4__SH__IH], ID = s.v[AI_QWEN_4__SH__ID], RATIO = s.v[AI_QWEN_4__SH__RATIO];
    const uint64_t IW = IH * ID + ID, best = s.v[AI_QWEN_4__SH__BUDGET] / RATIO, PICK = best * RATIO + RATIO - 1u;
    const uint64_t first = argv[6].args[0], to = first + n;
    /* rows 0 … dense − 1 choose every block (their positions at most PICK − 1), the rest each its own */
    const uint64_t dense = first >= PICK ? 0u : (PICK - first < n ? PICK - first : n);
    const uint64_t b_lo = first / RATIO, nb = to / RATIO - b_lo;             /* the blocks the chunk finishes */
    if (QH % KVH != 0u || ROT > AD || ROT > ID || ROT % 2u != 0u || first >= (1ull << 24)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__Q) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__K)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__V) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__O)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__QN, AD) || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__KN, AD)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__IX) || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__IQN, ID)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__IKN, ID))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS], cs = s.at[AI_QWEN_4__SH__CS];
    const uint64_t scores = s.at[AI_QWEN_4__SH__SCORES];
    uint64_t next = scratch;
    const uint64_t pairs = ai_qwen_4__layer__zzprivate_take(&next, 4u * n), vpairs = ai_qwen_4__layer__zzprivate_take(&next, 4u * n);
    const uint64_t mr = ai_qwen_4__layer__zzprivate_take(&next, n * H), qg = ai_qwen_4__layer__zzprivate_take(&next, n * 2u * QW);
    const uint64_t kk = ai_qwen_4__layer__zzprivate_take(&next, n * KVW), qn = ai_qwen_4__layer__zzprivate_take(&next, n * QW);
    const uint64_t att = ai_qwen_4__layer__zzprivate_take(&next, n * QW), gated = ai_qwen_4__layer__zzprivate_take(&next, n * QW);
    const uint64_t arot = ai_qwen_4__layer__zzprivate_take(&next, n * QW);
    /* the indexer's (▶ the position's verb): its map a row, the chosen rows' query heads gathered and normed, the blocks'
     * zeros, means and angles, and SPARSE chosen rows' scores, positions, counts, keys and values at a time */
    const uint64_t ixo = ai_qwen_4__layer__zzprivate_take(&next, n * IW);
    const uint64_t iqc = ai_qwen_4__layer__zzprivate_take(&next, (n - dense) * IH * ID);
    const uint64_t iq = ai_qwen_4__layer__zzprivate_take(&next, (n - dense) * IH * ID);
    const uint64_t zeros = ai_qwen_4__layer__zzprivate_take(&next, nb * RATIO * ID), pn = ai_qwen_4__layer__zzprivate_take(&next, nb * ID);
    const uint64_t csb = ai_qwen_4__layer__zzprivate_take(&next, nb * 2u * ROT);
    const uint64_t SP = s.v[AI_QWEN_4__SH__SPARSE] < n - dense ? s.v[AI_QWEN_4__SH__SPARSE] : n - dense;
    const uint64_t pools = to / RATIO;                                       /* a chosen row's scores' room: the chunk's last */
    const uint64_t sc = ai_qwen_4__layer__zzprivate_take(&next, 2u * SP * pools);
    const uint64_t idx = ai_qwen_4__layer__zzprivate_take(&next, 2u * SP * PICK), cnt = ai_qwen_4__layer__zzprivate_take(&next, 2u * SP);
    const uint64_t kg = ai_qwen_4__layer__zzprivate_take(&next, SP * PICK * KVW);
    const uint64_t vg = ai_qwen_4__layer__zzprivate_take(&next, SP * PICK * KVW);
    const uint64_t dense_scores = dense * QH * (first + dense), chosen_scores = SP * QH * PICK;
    if (!nn__primitives__fits(n * H, m_room) || !nn__primitives__fits(n * H, y_room) || !nn__primitives__fits(to * KVW, kc_room)
     || !nn__primitives__fits(to * KVW, vc_room) || !nn__primitives__fits(to * ID, ik_room)
     || !nn__primitives__fits((to / RATIO) * ID, ip_room)
     || s.room[AI_QWEN_4__SH__SCORES] / 4u < (dense_scores > chosen_scores ? dense_scores : chosen_scores)
     || s.room[AI_QWEN_4__SH__CS] / 4u < n * ROT || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH]
     || (dense < n && SP == 0u))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    const float eps = s.r[AI_QWEN_4__SH__EPS];
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)pairs, n, 1u, 0u, 1u, 0u);
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)vpairs, n, 1u, 0u, 1u, first);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)mr, (const uint16_t*)(uintptr_t)m, (const uint16_t*)(uintptr_t)signs, n * H, over);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__Q, m, mr, qg, pairs, n, 2u * QW, H);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__K, m, mr, kk, pairs, n, KVW, H);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__V, m, mr, vc, vpairs, n, KVW, H);   /* row r at `first + r` */
    /* every head's query normed and roped on its first ROT; every key so, straight into its cache row */
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)qn, (const uint16_t*)(uintptr_t)qg, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__QN],
                        AD, n * QH, 2u * AD, AD, eps, over);
    nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)qn, (const uint16_t*)(uintptr_t)qn, (const float*)(uintptr_t)cs, n, QH, AD, QW, ROT, over);
    const uint64_t kfirst = kc + 2u * first * KVW;
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)kfirst, (const uint16_t*)(uintptr_t)kk, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__KN],
                        AD, n * KVH, AD, AD, eps, over);
    nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)kfirst, (const uint16_t*)(uintptr_t)kfirst, (const float*)(uintptr_t)cs, n, KVH, AD, KVW, ROT, over);
    /* the indexer: its map of every row, each row's key into `ik`, and every block the chunk finishes pooled into `ip` */
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__IX, m, mr, ixo, pairs, n, IW, H);
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)(ik + 2u * first * ID), ID, (const uint16_t*)(uintptr_t)(ixo + 2u * IH * ID), IW, ID, n);
    if (nb != 0u) ai_qwen_4__layer__zzprivate_pool(nn, over, &t, &s, ik, ip, b_lo, nb, zeros, pn, csb);
    /* rows that choose every block: over positions 0 … first + r, as before the indexer */
    if (dense != 0u) {
        nn->nn__matrix__attention_causal_scores_grouped((float*)(uintptr_t)scores, (const uint16_t*)(uintptr_t)qn, (const uint16_t*)(uintptr_t)kc,
                                               QH, KVH, AD, first, dense);
        nn->nn__matrix__attention_causal_softmax((float*)(uintptr_t)scores, QH, first, dense);
        nn->nn__matrix__attention_causal_mix((uint16_t*)(uintptr_t)att, (const float*)(uintptr_t)scores, (const uint16_t*)(uintptr_t)vc,
                                    QH, KVH, AD, first, dense, over);
    }
    /* the rest, a row at a time: its indexer query normed and roped, the positions it chooses, attended as a position's */
    if (dense < n) {
        const uint64_t rest = n - dense;
        nn->nn__matrix__copy((uint16_t*)(uintptr_t)iqc, IH * ID, (const uint16_t*)(uintptr_t)(ixo + 2u * dense * IW), IW, IH * ID, rest);
        nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)iq, (const uint16_t*)(uintptr_t)iqc, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__IQN],
                            ID, rest * IH, ID, ID, eps, over);
        nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)iq, (const uint16_t*)(uintptr_t)iq, (const float*)(uintptr_t)(cs + 4u * dense * ROT),
                         rest, IH, ID, IH * ID, ROT, over);
        /* ⭐ SP ROWS AT ONCE (NN-234), each its own choice — nn's rows doors, the indexer's each the one-row door's to the
         *   bit (NN-115 ③): its finished blocks' scores, the best of them and its unfinished block's positions, their keys
         *   and values gathered, then the scores, the softmax and the mix over each row's own count. A row at a time was
         *   five launches of a few heads each — `MEASURED` node03, one MI50, a 20k prompt: 80.5 s of the card's 158.6 s
         *   (measurements/2026-11-30_flash_next_group_node03.md ④) */
        for (uint64_t r0 = dense; r0 < n; r0 += SP) {
            const uint64_t b = n - r0 < SP ? n - r0 : SP, len0 = first + r0 + 1u;
            nn->nn__matrix__attention_index_scores((float*)(uintptr_t)sc, pools, (const uint16_t*)(uintptr_t)(iq + 2u * (r0 - dense) * IH * ID),
                                     (const uint16_t*)(uintptr_t)s.at[AI_QWEN_4__SH__ONES], (const uint16_t*)(uintptr_t)ip, IH, ID, len0,
                                     RATIO, b, 1.0f / sqrtf((float)ID));
            nn->nn__matrix__attention_index_select((uint32_t*)(uintptr_t)idx, PICK, (uint32_t*)(uintptr_t)cnt, (const float*)(uintptr_t)sc, pools,
                                     best, RATIO, len0, b, 0u);
            nn->nn__matrix__attention_index_gather((uint16_t*)(uintptr_t)kg, PICK * KVW, (const uint16_t*)(uintptr_t)kc, (const uint32_t*)(uintptr_t)idx,
                                     PICK, (const uint32_t*)(uintptr_t)cnt, PICK, KVW, b);
            nn->nn__matrix__attention_index_gather((uint16_t*)(uintptr_t)vg, PICK * KVW, (const uint16_t*)(uintptr_t)vc, (const uint32_t*)(uintptr_t)idx,
                                     PICK, (const uint32_t*)(uintptr_t)cnt, PICK, KVW, b);
            nn->nn__matrix__attention_score((float*)(uintptr_t)scores, QH * PICK, (const uint16_t*)(uintptr_t)(qn + 2u * r0 * QW), QW,
                                                 (const uint16_t*)(uintptr_t)kg, PICK * KVW, (const uint32_t*)(uintptr_t)cnt, QH, KVH,
                                                 AD, PICK, b);
            nn->nn__matrix__attention_softmax_lengths((float*)(uintptr_t)scores, QH * PICK, (const uint32_t*)(uintptr_t)cnt, QH, b);
            nn->nn__matrix__attention_mix((uint16_t*)(uintptr_t)(att + 2u * r0 * QW), QW, (const float*)(uintptr_t)scores, QH * PICK,
                                      (const uint16_t*)(uintptr_t)vg, PICK * KVW, (const uint32_t*)(uintptr_t)cnt, QH, KVH, AD, b, over);
        }
    }
    /* gated by σ of its heads' gates, the output projection */
    nn->nn__matrix__attention_gate((uint16_t*)(uintptr_t)gated, (const uint16_t*)(uintptr_t)att, (const uint16_t*)(uintptr_t)qg, n * QH, AD, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)arot, (const uint16_t*)(uintptr_t)gated, (const uint16_t*)(uintptr_t)signs, n * QW, over);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__O, gated, arot, y, pairs, n, H, QW);
    return nn_abi__answer__operand(&argv[8]);
}

/* ── `(ai_qwen_4__shared_rows x xr table out n shape)` -> `out` ───────────────────────────────────────────────────── */
static sys__heap_node ai_qwen_4__shared_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t x = 0, x_room = 0, xr = 0, xr_room = 0, out = 0, out_room = 0;
    if (!nn__primitives__room(&argv[0], &x, &x_room) || !nn__primitives__room(&argv[1], &xr, &xr_room)
     || !nn__primitives__room(&argv[3], &out, &out_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    uint64_t n = 0u;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 2u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!ai_qwen_4__rows__zzprivate_n(&argv[4], &s, &n)) return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], I = s.v[AI_QWEN_4__SH__INTER];
    if (!ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__SG) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__SU)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__SD) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__SEG))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS];
    uint64_t next = scratch;
    const uint64_t pairs = ai_qwen_4__layer__zzprivate_take(&next, 4u * n);
    const uint64_t sgo = ai_qwen_4__layer__zzprivate_take(&next, n * I), suo = ai_qwen_4__layer__zzprivate_take(&next, n * I);
    const uint64_t sact = ai_qwen_4__layer__zzprivate_take(&next, n * I), sactr = ai_qwen_4__layer__zzprivate_take(&next, n * I);
    const uint64_t sdo = ai_qwen_4__layer__zzprivate_take(&next, n * H), segv = ai_qwen_4__layer__zzprivate_take(&next, n);
    const uint64_t segs = ai_qwen_4__layer__zzprivate_take(&next, n);
    if (!nn__primitives__fits(n * H, x_room) || !nn__primitives__fits(n * H, xr_room) || !nn__primitives__fits(n * H, out_room)
     || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)pairs, n, 1u, 0u, 1u, 0u);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__SG, x, xr, sgo, pairs, n, I, H);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__SU, x, xr, suo, pairs, n, I, H);
    nn->nn__vector__silu_multiply((uint16_t*)(uintptr_t)sact, (const uint16_t*)(uintptr_t)sgo, (const uint16_t*)(uintptr_t)suo, n * I, over);
    nn->nn__matrix__hadamard_ladder((uint16_t*)(uintptr_t)sactr, (const uint16_t*)(uintptr_t)sact, (const uint16_t*)(uintptr_t)signs, I, n, over);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__SD, sact, sactr, sdo, pairs, n, H, I);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__SEG, x, xr, segv, pairs, n, 1u, H);
    nn->nn__vector__sigmoid_fp16_fp16((uint16_t*)(uintptr_t)segs, (const uint16_t*)(uintptr_t)segv, n, over);
    /* each row's shared answer by its own gate, every row at once (NN-234), each element `scale_at`'s to the bit */
    nn->nn__matrix__scale_by_element((uint16_t*)(uintptr_t)out, (const uint16_t*)(uintptr_t)sdo, (const uint16_t*)(uintptr_t)segs, H, n, over);
    return nn_abi__answer__operand(&argv[3]);
}

/* ── `(ai_qwen_4__route_rows m mr table logits hands n shape)` -> `logits` ────────────────────────────────────────── */
static sys__heap_node ai_qwen_4__route_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t m = 0, m_room = 0, mr = 0, mr_room = 0, lg = 0, lg_room = 0, hands = 0, h_room = 0;
    if (!nn__primitives__room(&argv[0], &m, &m_room) || !nn__primitives__room(&argv[1], &mr, &mr_room)
     || !nn__primitives__room(&argv[3], &lg, &lg_room) || !nn__primitives__room(&argv[4], &hands, &h_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    uint64_t n = 0u;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 2u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!ai_qwen_4__rows__zzprivate_n(&argv[5], &s, &n)) return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], E = s.v[AI_QWEN_4__SH__EXPERTS], HAND = s.v[AI_QWEN_4__SH__HAND];
    if (!ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__GATE) || HAND % 2u != 0u || HAND < 2u * H)
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS];
    uint64_t next = scratch;
    const uint64_t pairs = ai_qwen_4__layer__zzprivate_take(&next, 4u * n);
    if (!nn__primitives__fits(n * H, m_room) || !nn__primitives__fits(n * H, mr_room) || !nn__primitives__fits(n * E, lg_room)
     || n * HAND > h_room || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)pairs, n, 1u, 0u, 1u, 0u);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)mr, (const uint16_t*)(uintptr_t)m, (const uint16_t*)(uintptr_t)signs, n * H, over);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__GATE, m, mr, lg, pairs, n, E, H);
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)hands, HAND / 2u, (const uint16_t*)(uintptr_t)mr, H, H, n);
    return nn_abi__answer__operand(&argv[3]);
}

/* ── `(ai_qwen_4__route m mr table logits picks hand k shape)` -> `picks` ────────────────────────────────────────── */
static sys__heap_node ai_qwen_4__route__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t m = 0, m_room = 0, mr = 0, mr_room = 0, lg = 0, lg_room = 0, hand = 0, h_room = 0;
    if (!nn__primitives__room(&argv[0], &m, &m_room) || !nn__primitives__room(&argv[1], &mr, &mr_room)
     || !nn__primitives__room(&argv[3], &lg, &lg_room) || !nn__primitives__room(&argv[5], &hand, &h_room)
     || !sys__heap_node__carries_reference(argv[4].dtype) || !sys__node_array__is(argv[4].args[0])
     || argv[6].dtype != SYS__KIND__VALUE_INT)
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 2u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], E = s.v[AI_QWEN_4__SH__EXPERTS], k = argv[6].args[0], picks = argv[4].args[0];
    if (!ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__GATE)) return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    /* `nn__vector__top_k`'s bounds, as its verb refuses them */
    if (E == 0ull || E > (1ull << 24) || k == 0ull || k > NN__VECTOR__TOP_K_MAX || k > E || sys__node_array__length(picks) < k)
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    if (!nn__primitives__fits(H, m_room) || !nn__primitives__fits(H, mr_room) || !nn__primitives__fits(E, lg_room)
     || !nn__primitives__fits(H + k, h_room))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)mr, (const uint16_t*)(uintptr_t)m, (const uint16_t*)(uintptr_t)s.at[AI_QWEN_4__SH__SIGNS],
                           H, over);
    ai_qwen_4__layer__zzprivate_mv(nn, over, &t, AI_QWEN_4__LT__GATE, m, mr, lg, E, H);
    /* the hand's `mr` queued before the top-k, which waits for its kernel; its weights written into the hand itself */
    nn->nn__vector__copy((uint16_t*)(uintptr_t)hand, (const uint16_t*)(uintptr_t)mr, H);
    const uint64_t fault = nn__routed__top_k_scored(ctx, nn, picks, hand + 2u * H, lg, 0ull, 1.0f, E, k, NN__ROUTED__BIASED, 0);
    if (fault != 0u) return sys__engine__abi__error(fault);
    return nn_abi__answer__operand(&argv[4]);
}

/* ── `(ai_qwen_4__ngram_rows rows ngram_rows base table history first n shape)` -> `rows` ───────────────────────────────
 * The program's n-gram site over a chunk's `n` rows at once — rows `base … base + n` of `rows` (S floats a row) and of
 * `ngram_rows` (H halves a row), at positions `first … first + n` — where the words take it a row at a time
 * (`ngram_over_rows`). Each step but the key and value maps is the words' arithmetic element for element, so the bits are
 * a row at a time's:
 *   · the rotation, then the key and value maps, a GEMM each over the rows (the rows sites' `gemm`) — summed in the
 *     GEMM's own order, held to a row at a time's by a bound (CLAUDE.md: two forms);
 *   · each row's key and value side by side, as the gate reads them; the streams before the gate copied aside, the gate a
 *     launch a row (nn has no rows door for it), the streams after it copied beside them;
 *   · the gated values — after less before — one post over every row's elements (nn's post is an expression an element,
 *     whatever its width), its answer y the convolution's zeros; each stream of them normed into the history's rows
 *     `first … first + n` by nn's rows norm, a row the one-row door's bytes;
 *   · each tap's product over the rows whose earlier position is not before the first (the others' convolution untouched,
 *     as the words skip the tap), its tap the same S halves on every row (`nn__matrix__copy` reading its one row again),
 *     added in the taps' order; silu against ones laid as many rows; the add into the streams one post.
 * The convolution of row r reads the history's rows up to `first + r`, which every row's norm writes before any tap
 * reads them. The scratch: the pairs, the key and value rows, a block of 4·S halves a row that holds the rotation and the
 * maps' answers, then the streams before and after the gate, then a tap's product and the tap's rows, and the
 * convolution. */
static sys__heap_node ai_qwen_4__ngram_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t sr = 0, sr_room = 0, nr = 0, nr_room = 0, hist = 0, hist_room = 0;
    if (argv[2].dtype != SYS__KIND__VALUE_INT || argv[5].dtype != SYS__KIND__VALUE_INT
     || !nn__primitives__room(&argv[0], &sr, &sr_room) || !nn__primitives__room(&argv[1], &nr, &nr_room)
     || !nn__primitives__room(&argv[4], &hist, &hist_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_qwen_4__table t;
    ai_qwen_4__shape s;
    uint64_t n = 0u;
    const uint64_t fault_reason = ai_qwen_4__layer__zzprivate_open(argv, argc, 3u, &t, &s);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    if (!ai_qwen_4__rows__zzprivate_n(&argv[6], &s, &n)) return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t H = s.v[AI_QWEN_4__SH__HIDDEN], M = s.v[AI_QWEN_4__SH__STREAMS], S = M * H;
    const uint64_t T = s.v[AI_QWEN_4__SH__TAPS], DIL = s.v[AI_QWEN_4__SH__DILATION];
    const uint64_t base = argv[2].args[0], first = argv[5].args[0];
    bool taps_fit = true;
    for (uint64_t tap = 0u; tap < T && tap < AI_QWEN_4__NGRAM_TAPS; ++tap)
        taps_fit = taps_fit && ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__NTAP + (unsigned)tap, S);
    if (T > AI_QWEN_4__NGRAM_TAPS || !taps_fit || M > 4u || base >= (1ull << 24) || first >= (1ull << 24)
     || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__NK) || !ai_qwen_4__table__zzpackage_matrix(&t, AI_QWEN_4__LT__NV)
     || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__NN, S) || !ai_qwen_4__table__zzpackage_vector(&t, AI_QWEN_4__LT__NG, S))
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_TABLE);
    const uint64_t scratch = s.at[AI_QWEN_4__SH__SCRATCH], signs = s.at[AI_QWEN_4__SH__SIGNS], ones = s.at[AI_QWEN_4__SH__ONES];
    const uint64_t diff = s.at[AI_QWEN_4__SH__DIFF], add = s.at[AI_QWEN_4__SH__ADD];
    uint64_t next = scratch;
    const uint64_t pairs = ai_qwen_4__layer__zzprivate_take(&next, 4u * n), kv = ai_qwen_4__layer__zzprivate_take(&next, n * (S + H));
    const uint64_t gs = ai_qwen_4__layer__zzprivate_take(&next, 4u * n * S), conv = ai_qwen_4__layer__zzprivate_take(&next, n * S);
    /* inside `gs`: first the rotated rows and the two maps' answers, then the streams (before the gate at its second half),
     * then a tap's product and its rows */
    uint64_t inner = gs;
    const uint64_t nrr = ai_qwen_4__layer__zzprivate_take(&inner, n * H), kb = ai_qwen_4__layer__zzprivate_take(&inner, n * S);
    const uint64_t vb = ai_qwen_4__layer__zzprivate_take(&inner, n * H);
    uint64_t later = gs;
    const uint64_t ct = ai_qwen_4__layer__zzprivate_take(&later, n * S), rep = ai_qwen_4__layer__zzprivate_take(&later, n * S);
    const uint64_t chunk = sr + 4u * base * S;
    if (4u * (base + n) * S > sr_room || !nn__primitives__fits((base + n) * H, nr_room)
     || !nn__primitives__fits((first + n) * S, hist_room) || 4u * 8u > s.room[AI_QWEN_4__SH__DIFF]
     || 4u * 3u > s.room[AI_QWEN_4__SH__ADD] || inner - gs > 8u * n * S || later - gs > 8u * n * S
     || next - scratch > s.room[AI_QWEN_4__SH__SCRATCH])
        return sys__engine__abi__error(AI_QWEN_4__LAYER__FAULT_ROOM);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    const float eps = s.r[AI_QWEN_4__SH__EPS];
    /* the key (S halves a row) and the value (H) of every row, then side by side a row, as the gate reads them */
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)pairs, n, 1u, 0u, 1u, 0u);
    const uint64_t rows_in = nr + 2u * base * H;
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)nrr, (const uint16_t*)(uintptr_t)rows_in, (const uint16_t*)(uintptr_t)signs, n * H, over);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__NK, rows_in, nrr, kb, pairs, n, S, H);
    ai_qwen_4__rows__zzprivate_gemm(nn, over, &t, AI_QWEN_4__LT__NV, rows_in, nrr, vb, pairs, n, H, H);
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)kv, S + H, (const uint16_t*)(uintptr_t)kb, S, S, n);
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)(kv + 2u * S), S + H, (const uint16_t*)(uintptr_t)vb, H, H, n);
    /* the streams before the gate into the second half of `gs`, the gate in place a row at a time, the streams after it
     * into the first half */
    nn->nn__vector__copy((uint16_t*)(uintptr_t)(gs + 4u * n * S), (const uint16_t*)(uintptr_t)chunk, 2u * n * S);
    for (uint64_t r = 0u; r < n; ++r)
        nn->nn__vector__engram_gate_fp32((float*)(uintptr_t)(chunk + 4u * r * S), (const uint16_t*)(uintptr_t)(kv + 2u * r * (S + H)),
                                         (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__NG], H, M, eps);
    nn->nn__vector__copy((uint16_t*)(uintptr_t)gs, (const uint16_t*)(uintptr_t)chunk, 2u * n * S);
    /* the convolution's zeros, the post's y; the gated values into the first half, each stream of them normed into the
     * history */
    nn->nn__vector__zero((uint16_t*)(uintptr_t)conv, n * S);
    nn->nn__vector__attention_hyper_connection_post_fp32((float*)(uintptr_t)gs, (const float*)(uintptr_t)gs, (const uint16_t*)(uintptr_t)conv,
                                                         (const float*)(uintptr_t)diff, n * S, 2u);
    nn->nn__matrix__rmsnorm_fp32_fp16_fp16((uint16_t*)(uintptr_t)(hist + 2u * first * S), (const float*)(uintptr_t)gs,
                                           (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__NN], H, n * M, M, eps, over);
    /* the dilated convolution, the earliest tap first: rows `from … n` take the tap, their earlier rows `lag` before them */
    for (uint64_t tap = 0u; tap < T; ++tap) {
        const uint64_t lag = (T - 1u - tap) * DIL, from = lag > first ? lag - first : 0u;
        if (from >= n) continue;
        const uint64_t m = n - from;
        nn->nn__matrix__copy((uint16_t*)(uintptr_t)rep, S, (const uint16_t*)(uintptr_t)t.at[AI_QWEN_4__LT__NTAP + (unsigned)tap], 0u, S, m);
        nn->nn__vector__pointwise_multiply_fp16_fp16_fp16((uint16_t*)(uintptr_t)ct, (const uint16_t*)(uintptr_t)(hist + 2u * (first + from - lag) * S),
                                                         (const uint16_t*)(uintptr_t)rep, m * S, over);
        nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)(conv + 2u * from * S), (const uint16_t*)(uintptr_t)(conv + 2u * from * S),
                                           (const uint16_t*)(uintptr_t)ct, m * S, over);
    }
    /* silu against ones, added into every stream of every row */
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)rep, S, (const uint16_t*)(uintptr_t)ones, 0u, S, n);
    nn->nn__vector__silu_multiply((uint16_t*)(uintptr_t)ct, (const uint16_t*)(uintptr_t)conv, (const uint16_t*)(uintptr_t)rep, n * S, over);
    nn->nn__vector__attention_hyper_connection_post_fp32((float*)(uintptr_t)chunk, (const float*)(uintptr_t)chunk, (const uint16_t*)(uintptr_t)ct,
                                                         (const float*)(uintptr_t)add, n * S, 1u);
    return nn_abi__answer__operand(&argv[0]);
}

SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__gated_pre__zzabi_adapter, ai_qwen_4__gated_pre__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__attention__zzabi_adapter, ai_qwen_4__attention__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__deltanet__zzabi_adapter,  ai_qwen_4__deltanet__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__shared__zzabi_adapter,    ai_qwen_4__shared__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__gated_pre_rows__zzabi_adapter, ai_qwen_4__gated_pre_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__inject_rows__zzabi_adapter,    ai_qwen_4__inject_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__deltanet_rows__zzabi_adapter,  ai_qwen_4__deltanet_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__attention_rows__zzabi_adapter, ai_qwen_4__attention_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__shared_rows__zzabi_adapter,    ai_qwen_4__shared_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__route_rows__zzabi_adapter,     ai_qwen_4__route_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__route__zzabi_adapter,          ai_qwen_4__route__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_qwen_4__ngram_rows__zzabi_adapter,     ai_qwen_4__ngram_rows__zzabi_apply)

#endif /* SILVANN__PACKAGES_AI_QWEN_4_CPU_OPCODES_LAYER__ABI_CUH */
