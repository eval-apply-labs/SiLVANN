#ifndef SILVANN__PACKAGES_AI_Z__GLM_5_3_CPU_OPCODES_LAYER__ABI_CUH
#define SILVANN__PACKAGES_AI_Z__GLM_5_3_CPU_OPCODES_LAYER__ABI_CUH
/* ══ GLM 5.3 FLASH'S LAYER, A VERB A DEVICE SEAM ═════════════════════════════════════════════════════════════ The four
 * residual streams go in and come out in place. A site's verb collapses them into its input
 * (`nn__vector__attention_hyper_connection_pre`), norms it, runs the sublayer and mixes the streams again with its output
 * (`nn__vector__attention_hyper_connection_post`) — the attention site whole in one verb, the MLP site whole when it is dense,
 * and cut in three where the routed experts run on another worker. Every matrix is a TurboQuant record rotated along
 * its input, so each is handed its input rotated; the router is lossless and reads it as it is. ▶
 * `contracts/objects/layer.cuh` for the tables. */

#include <math.h>
#include <stdlib.h>                       /* the attention's lever, read from the environment: getenv */
#include "../table.cuh"
#include "../../../nn/cpu/routed__header.cuh"   /* the routed experts, as nn runs them */


/* The operands every site verb starts with: the streams, and its table read. */
static inline bool ai_z__glm_5_3__layer__zzprivate_open(const sys__heap_node* argv, uint64_t* streams, uint64_t* s_room) {
    return sys__heap_node__carries_reference(argv[1].dtype) && sys__node_array__is(argv[1].args[0])
        && nn__primitives__room(&argv[0], streams, s_room);
}

/* Row `row` of a buffer of rows `width` halves wide: the address moved to it, the room what is left from there. */
static inline bool ai_z__glm_5_3__layer__zzprivate_row(uint64_t* streams, uint64_t* s_room, uint64_t row, uint64_t width) {
    const uint64_t skip = 2u * width * row;
    if (row >= AI_Z__GLM_5_3__ROWS_MAX || width > (1ull << 32) || *s_room < skip) return false;
    *streams += skip;
    *s_room -= skip;
    return true;
}

/* ⭐ ONE PLAIN RESIDUAL WHERE A TABLE SAYS `MULT` 0 — the MTP layer's (layer 45: no hyper-connection of its own, its
 *   residual one row of `H`): the site's input is the residual itself, and its output is added back onto it. The tables'
 *   hyper-connection cells are then never read. ▶ `ai_z__glm_5_3__layer__zzprivate_width`. */
static inline uint64_t ai_z__glm_5_3__layer__zzprivate_width(uint64_t M, uint64_t H) { return (M == 0u ? 1u : M) * H; }

/* The site's input: the streams collapsed by the site's map (its weights into the scratch's carry), then normed — or, with
 * `M` 0, the one residual, normed. */
static inline void ai_z__glm_5_3__layer__zzprivate_collapse(const nn__dispatcher* nn, unsigned int* over, const uint64_t* at,
                                                         uint64_t scratch, uint64_t streams, uint64_t xin, uint64_t h,
                                                         uint64_t H, uint64_t M, uint64_t iters, float eps, float hc_eps) {
    if (M == 0u) {
        nn->nn__vector__copy((uint16_t*)(uintptr_t)(xin), (const uint16_t*)(uintptr_t)(streams), H);
        nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(h), (const uint16_t*)(uintptr_t)(xin), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__NORM]), H, eps, over);
        return;
    }
    nn->nn__vector__attention_hyper_connection_logits((float*)(uintptr_t)scratch + NN__HYPER__MIX(M), (const uint16_t*)(uintptr_t)(streams), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__HC_FN]),
                        H, M, eps);
    nn->nn__vector__attention_hyper_connection_pre((uint16_t*)(uintptr_t)(xin), (float*)(uintptr_t)scratch, (const uint16_t*)(uintptr_t)(streams), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__HC_BASE]),
                     (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__HC_SCALE]), H, M, iters, hc_eps, over);
    nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(h), (const uint16_t*)(uintptr_t)(xin), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__NORM]), H, eps, over);
}

/* The streams mixed again with the sublayer's output `y`, by the weights the collapse left in the carry — or, with `M` 0,
 * `y` added onto the one residual. */
static inline void ai_z__glm_5_3__layer__zzprivate_place(const nn__dispatcher* nn, unsigned int* over, uint64_t scratch,
                                                      uint64_t streams, uint64_t y, uint64_t H, uint64_t M) {
    if (M == 0u) {
        nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)(streams), (const uint16_t*)(uintptr_t)(streams), (const uint16_t*)(uintptr_t)(y), H, over);
        return;
    }
    nn->nn__vector__attention_hyper_connection_post((uint16_t*)(uintptr_t)(streams), (const uint16_t*)(uintptr_t)(streams), (const uint16_t*)(uintptr_t)(y), (const float*)(uintptr_t)scratch, H, M, over);
}

static inline void ai_z__glm_5_3__layer__zzprivate_gemv(const nn__dispatcher* nn, unsigned int* over, const uint64_t* at,
                                                     const uint64_t* room, unsigned plane, uint64_t out, uint64_t x,
                                                     uint64_t d, uint64_t rows, uint64_t cols) {
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(out), (const uint8_t*)(uintptr_t)(at[plane]), room[plane], (const uint8_t*)(uintptr_t)(at[plane + 1u]), room[plane + 1u],
                           (const uint16_t*)(uintptr_t)(x), d, rows, cols, over);
}

/* ⭐ A TENSOR-PARALLEL GROUP's TWO TRAILING ARGUMENTS (NN-99 ④, ▶ ai_deepseek_4's) — its number and the buffer its sums
 * land in, `H` halves at least — into `tp`: the group, the buffer, its room. ⛳ The streams' mix is not linear in the
 * sublayer's output across cards — `res · streams` would count once a card — so the group's sum is taken of the output,
 * between the last projection and the place, and every card places the same sum. Nothing but a reduce writes the buffer:
 * between two reduces the group's other cards read it (nn's `contracts/objects/partials.cuh`). False when they are not
 * there or are wrong. */
static inline bool ai_z__glm_5_3__layer__zzprivate_tp(const sys__heap_node* argv, unsigned first, uint64_t H, uint64_t* tp) {
    uint64_t sum = 0, s_room = 0;
    if (argv[first].dtype != SYS__KIND__VALUE_INT || !nn__primitives__room(&argv[first + 1u], &sum, &s_room)
     || !nn__primitives__fits(H, s_room))
        return false;
    tp[0] = argv[first].args[0];
    tp[1] = sum;
    tp[2] = s_room;
    return true;
}

/* The sublayer's output `y` placed — under a group (`tp`), the group's sum of every card's `y`. 0, or the fault. */
static inline uint64_t ai_z__glm_5_3__layer__zzprivate_place_group(sys__engine__ctx* ctx, const nn__dispatcher* nn, unsigned int* over,
                                                                  uint64_t scratch, uint64_t streams, uint64_t y, uint64_t H,
                                                                  uint64_t M, const uint64_t* tp) {
    if (tp != 0) {
        if (!nn__primitives__fits(H, tp[2])) return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
        const uint64_t f = nn__partials__reduce_onto(ctx, nn, tp[0], y, tp[1], H, 0u);
        if (f != 0u) return f;
        y = tp[1];
    }
    ai_z__glm_5_3__layer__zzprivate_place(nn, over, scratch, streams, y, H, M);
    return 0u;
}

/* `(ai_z__glm_5_3__kda streams table)` -> `streams`. The attention site of a KDA layer: q, k, v, the forget gate's and the
 * output gate's first projections and β's logits in one grouped launch, the three short convolutions, the gates' second
 * projections on their rotated ranks, the step, the output projection. */
static uint64_t ai_z__glm_5_3__kda__zzprivate_row(const sys__heap_node* argv, sys__engine__ctx* ctx, uint64_t row, const uint64_t* tp) {
    uint64_t streams = 0, s_room = 0;
    if (!ai_z__glm_5_3__layer__zzprivate_open(argv, &streams, &s_room)) return SYS__OPCODES__FAULT_TYPE;
    uint64_t at[AI_Z__GLM_5_3__KDA__TABLE], room[AI_Z__GLM_5_3__KDA__TABLE], v[AI_Z__GLM_5_3__KDA__TABLE];
    float r[AI_Z__GLM_5_3__KDA__TABLE];
    if (!ai_z__glm_5_3__table__zzpackage_read(argv[1].args[0], AI_Z__GLM_5_3__KDA__PLANES, AI_Z__GLM_5_3__KDA__EPS, AI_Z__GLM_5_3__KDA__TABLE,
                                           at, room, v, r))
        return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    const uint64_t H = v[AI_Z__GLM_5_3__KDA__HIDDEN], M = v[AI_Z__GLM_5_3__KDA__MULT], heads = v[AI_Z__GLM_5_3__KDA__HEADS];
    const uint64_t hd = v[AI_Z__GLM_5_3__KDA__HEAD_DIM], KW = heads * hd;
    const uint64_t* d = &v[AI_Z__GLM_5_3__KDA__D];            /* q k v fa ga b fb gb o */
    if (!ai_z__glm_5_3__layer__zzprivate_row(&streams, &s_room, row, M * H)) return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    if (H == 0u || M == 0u || M > NN__HYPER__MULT_MAX || heads == 0u || hd == 0u || H > (1ull << 24) || KW > (1ull << 24)
     || !nn__primitives__fits(M * H, s_room) || room[AI_Z__GLM_5_3__KDA__STATE] < heads * hd * hd * 4u
     || !nn__primitives__fits(9u * KW, room[AI_Z__GLM_5_3__KDA__WINDOW]))
        return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    /* scratch, halves after the carry: xin · h · hr · [q k v fa ga fb b] · conved · far · gar · gate · ko · kor · y */
    const uint64_t proj_n = 4u * KW + 2u * hd + heads;
    const uint64_t need = AI_Z__GLM_5_3__CARRY(H) + 2u * (4u * H + proj_n + 3u * KW + 2u * hd + 3u * KW);
    if (room[AI_Z__GLM_5_3__KDA__SCRATCH] < need) return AI_Z__GLM_5_3__LAYER__FAULT_ROOM;
    const uint64_t scratch = at[AI_Z__GLM_5_3__KDA__SCRATCH], signs = at[AI_Z__GLM_5_3__KDA__SIGNS];
    const uint64_t xin = scratch + AI_Z__GLM_5_3__CARRY(H), h = xin + 2u * H, hr = h + 2u * H, proj = hr + 2u * H;
    const uint64_t fa = proj + 2u * 3u * KW, ga = fa + 2u * hd, fb = ga + 2u * hd, b = fb + 2u * KW;
    const uint64_t conved = proj + 2u * proj_n, far = conved + 2u * 3u * KW, gar = far + 2u * hd, gate = gar + 2u * hd;
    const uint64_t ko = gate + 2u * KW, kor = ko + 2u * KW, y = kor + 2u * KW;
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    unsigned int* over = ctx->fault_word;

    ai_z__glm_5_3__layer__zzprivate_collapse(nn, over, at, scratch, streams, xin, h, H, M, v[AI_Z__GLM_5_3__KDA__ITERS],
                                          r[AI_Z__GLM_5_3__KDA__EPS], r[AI_Z__GLM_5_3__KDA__HC_EPS]);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(hr), (const uint16_t*)(uintptr_t)(h), (const uint16_t*)(uintptr_t)(signs), H, over);
    nn__matrix_groups g = {};
    ai_z__glm_5_3__table__zzpackage_group(&g, 0u, at, AI_Z__GLM_5_3__KDA__Q, KW, d[0], 0u);
    ai_z__glm_5_3__table__zzpackage_group(&g, 1u, at, AI_Z__GLM_5_3__KDA__K, KW, d[1], KW);
    ai_z__glm_5_3__table__zzpackage_group(&g, 2u, at, AI_Z__GLM_5_3__KDA__V, KW, d[2], 2u * KW);
    ai_z__glm_5_3__table__zzpackage_group(&g, 3u, at, AI_Z__GLM_5_3__KDA__FA, hd, d[3], 3u * KW);
    ai_z__glm_5_3__table__zzpackage_group(&g, 4u, at, AI_Z__GLM_5_3__KDA__GA, hd, d[4], 3u * KW + hd);
    ai_z__glm_5_3__table__zzpackage_group(&g, 5u, at, AI_Z__GLM_5_3__KDA__B, heads, d[5], 4u * KW + 2u * hd);
    g.count = 6u;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(proj), g, (const uint16_t*)(uintptr_t)(hr), H, over);
    const unsigned conv[3] = {AI_Z__GLM_5_3__KDA__Q_CONV, AI_Z__GLM_5_3__KDA__K_CONV, AI_Z__GLM_5_3__KDA__V_CONV};
    for (unsigned i = 0u; i < 3u; ++i)
        nn->nn__deltanet__conv_step((uint16_t*)(uintptr_t)(conved + 2u * i * KW), (uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__KDA__WINDOW] + 2u * 3u * i * KW),
                                  (const uint16_t*)(uintptr_t)(at[conv[i]]), (const uint16_t*)(uintptr_t)(proj + 2u * i * KW), KW, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(far), (const uint16_t*)(uintptr_t)(fa), (const uint16_t*)(uintptr_t)(signs), hd, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(gar), (const uint16_t*)(uintptr_t)(ga), (const uint16_t*)(uintptr_t)(signs), hd, over);
    ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, AI_Z__GLM_5_3__KDA__FB, fb, far, d[6], KW, hd);
    ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, AI_Z__GLM_5_3__KDA__GB, gate, gar, d[7], KW, hd);
    nn->nn__vector__attention_kimi_delta_step((float*)(uintptr_t)at[AI_Z__GLM_5_3__KDA__STATE], (const uint16_t*)(uintptr_t)(conved), (const uint16_t*)(uintptr_t)(fb), (const uint16_t*)(uintptr_t)(b),
                    (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__KDA__DT_BIAS]), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__KDA__A_LOG]), (const uint16_t*)(uintptr_t)(gate),
                    (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__KDA__O_NORM]), (uint16_t*)(uintptr_t)(ko), heads, hd, r[AI_Z__GLM_5_3__KDA__LOWER],
                    r[AI_Z__GLM_5_3__KDA__EPS], over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(kor), (const uint16_t*)(uintptr_t)(ko), (const uint16_t*)(uintptr_t)(signs), KW, over);
    ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, AI_Z__GLM_5_3__KDA__O, y, kor, d[8], H, KW);
    const uint64_t f = ai_z__glm_5_3__table__zzpackage_masked(nn, over, argv[1].args[0], AI_Z__GLM_5_3__KDA__MASK, y, kor, 1u, H, KW,
                                                           AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    if (f != 0u) return f;
    return ai_z__glm_5_3__layer__zzprivate_place_group(ctx, nn, over, scratch, streams, y, H, M, tp);
}

/* `(ai_z__glm_5_3__mla streams table pos)` -> `streams`. The attention site of an MLA layer at position `pos`: q through its
 * rank, the latent normed and written rotated into the cache's row `pos`, the query absorbed into the latent, every head
 * attending rows `0..pos` of the cache as one kv head, the answer expanded by each head's value rows and projected. */
static uint64_t ai_z__glm_5_3__mla__zzprivate_row(const sys__heap_node* argv, sys__engine__ctx* ctx, uint64_t pos, uint64_t row,
                                               const uint64_t* tp) {
    uint64_t streams = 0, s_room = 0;
    if (!ai_z__glm_5_3__layer__zzprivate_open(argv, &streams, &s_room)) return SYS__OPCODES__FAULT_TYPE;
    uint64_t at[AI_Z__GLM_5_3__IDX__TABLE], room[AI_Z__GLM_5_3__IDX__TABLE], v[AI_Z__GLM_5_3__IDX__TABLE];
    float r[AI_Z__GLM_5_3__IDX__TABLE];
    if (!ai_z__glm_5_3__table__zzpackage_read(argv[1].args[0], AI_Z__GLM_5_3__MLA__PLANES, AI_Z__GLM_5_3__MLA__EPS, AI_Z__GLM_5_3__MLA__TABLE,
                                           at, room, v, r))
        return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    const uint64_t H = v[AI_Z__GLM_5_3__MLA__HIDDEN], M = v[AI_Z__GLM_5_3__MLA__MULT], heads = v[AI_Z__GLM_5_3__MLA__HEADS];
    const uint64_t QR = v[AI_Z__GLM_5_3__MLA__Q_RANK], LAT = v[AI_Z__GLM_5_3__MLA__LATENT], NOPE = v[AI_Z__GLM_5_3__MLA__NOPE];
    const uint64_t VD = v[AI_Z__GLM_5_3__MLA__V_DIM], len = pos + 1u, stride = NOPE + VD;
    const uint64_t* d = &v[AI_Z__GLM_5_3__MLA__D];            /* q_a kv_a q_b o */
    const uint64_t MH = ai_z__glm_5_3__layer__zzprivate_width(M, H);
    if (!ai_z__glm_5_3__layer__zzprivate_row(&streams, &s_room, row, MH)) return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    if (H == 0u || M > NN__HYPER__MULT_MAX || heads == 0u || QR == 0u || LAT == 0u || NOPE == 0u || VD == 0u || H > (1ull << 24)
     || heads > (1ull << 12) || LAT > (1ull << 16) || pos >= (1ull << 32) || !nn__primitives__fits(MH, s_room)
     || !nn__primitives__fits(heads * stride * LAT, room[AI_Z__GLM_5_3__MLA__KVB]))
        return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    /* the indexer, when the table carries it: its planes, its sizes, and which positions this query attends */
    const uint64_t table = argv[1].args[0];
    const bool indexed = sys__node_array__length(table) >= AI_Z__GLM_5_3__IDX__TABLE;
    uint64_t IH = 0u, ID = 0u, KP = 1u, TOPK = 0u, id_[4] = {0u, 0u, 0u, 0u};
    if (indexed) {
        sys__node_array_walk w;
        if (!sys__node_array__walk(table, AI_Z__GLM_5_3__MLA__TABLE, &w)) return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
        for (unsigned i = AI_Z__GLM_5_3__MLA__TABLE; i < AI_Z__GLM_5_3__IDX__PLANES; ++i, sys__node_array__next(&w)) {
            const sys__heap_node* n = sys__node_array__walk_cell(&w);
            if (n == 0 || !nn__primitives__room(n, &at[i], &room[i])) return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
        }
        uint64_t iv[AI_Z__GLM_5_3__IDX__TABLE - AI_Z__GLM_5_3__IDX__PLANES];
        for (unsigned i = AI_Z__GLM_5_3__IDX__PLANES; i < AI_Z__GLM_5_3__IDX__TABLE; ++i, sys__node_array__next(&w)) {
            const sys__heap_node* n = sys__node_array__walk_cell(&w);
            if (n == 0 || n->dtype != SYS__KIND__VALUE_INT) return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
            iv[i - AI_Z__GLM_5_3__IDX__PLANES] = n->args[0];
        }
        IH = iv[0]; ID = iv[1]; KP = iv[2]; TOPK = iv[3];
        for (unsigned i = 0u; i < 4u; ++i) id_[i] = iv[4u + i];
        if (IH == 0u || ID == 0u || KP == 0u || TOPK < KP || IH > 1024u || ID > 4096u
         || !nn__primitives__fits(KP * ID, room[AI_Z__GLM_5_3__IDX__KEYS]) || !nn__primitives__fits(KP * ID, room[AI_Z__GLM_5_3__IDX__GATES])
         || !nn__primitives__fits((len / KP + 1u) * ID, room[AI_Z__GLM_5_3__IDX__POOLED]) || room[AI_Z__GLM_5_3__IDX__SCORES] / 4u < len / KP + 1u
         || room[AI_Z__GLM_5_3__IDX__INDEX] / 4u < TOPK + KP || !nn__primitives__fits((TOPK + KP) * LAT, room[AI_Z__GLM_5_3__IDX__GATHER])
         || !nn__primitives__fits(KP * ID, room[AI_Z__GLM_5_3__IDX__APE]))
            return AI_Z__GLM_5_3__LAYER__FAULT_ROOM;
    }
    const uint64_t pools = len / KP, chosen_pools = indexed ? TOPK / KP : 0u, tail = len - pools * KP;
    const bool sparse = indexed && pools > chosen_pools;
    const uint64_t alen = sparse ? chosen_pools * KP + tail : len;          /* the positions this query attends */
    if (!nn__primitives__fits(len * LAT, room[AI_Z__GLM_5_3__MLA__CACHE]) || room[AI_Z__GLM_5_3__MLA__SCORES] / 4u < heads * alen)
        return AI_Z__GLM_5_3__LAYER__FAULT_ROOM;
    /* scratch, halves after the carry: xin · h · hr · [qa kv] · qn · qnr · ckn · q · qabs · olat · vh · vhr · y · [iq iw ik] */
    const uint64_t need = AI_Z__GLM_5_3__CARRY(H) + 2u * (4u * H + 3u * QR + 2u * LAT + heads * NOPE + 2u * heads * LAT + 2u * heads * VD
                                                       + IH * ID + IH + ID);
    if (room[AI_Z__GLM_5_3__MLA__SCRATCH] < need) return AI_Z__GLM_5_3__LAYER__FAULT_ROOM;
    const uint64_t scratch = at[AI_Z__GLM_5_3__MLA__SCRATCH], signs = at[AI_Z__GLM_5_3__MLA__SIGNS];
    const uint64_t xin = scratch + AI_Z__GLM_5_3__CARRY(H), h = xin + 2u * H, hr = h + 2u * H, qa = hr + 2u * H, kv = qa + 2u * QR;
    const uint64_t qn = kv + 2u * LAT, qnr = qn + 2u * QR, ckn = qnr + 2u * QR, q = ckn + 2u * LAT;
    const uint64_t qabs = q + 2u * heads * NOPE, olat = qabs + 2u * heads * LAT, vh = olat + 2u * heads * LAT;
    const uint64_t vhr = vh + 2u * heads * VD, y = vhr + 2u * heads * VD;
    const uint64_t cache = at[AI_Z__GLM_5_3__MLA__CACHE], kvb = at[AI_Z__GLM_5_3__MLA__KVB];
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    unsigned int* over = ctx->fault_word;

    ai_z__glm_5_3__layer__zzprivate_collapse(nn, over, at, scratch, streams, xin, h, H, M, v[AI_Z__GLM_5_3__MLA__ITERS],
                                          r[AI_Z__GLM_5_3__MLA__EPS], r[AI_Z__GLM_5_3__MLA__HC_EPS]);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(hr), (const uint16_t*)(uintptr_t)(h), (const uint16_t*)(uintptr_t)(signs), H, over);
    nn__matrix_groups g = {};
    ai_z__glm_5_3__table__zzpackage_group(&g, 0u, at, AI_Z__GLM_5_3__MLA__QA, QR, d[0], 0u);
    ai_z__glm_5_3__table__zzpackage_group(&g, 1u, at, AI_Z__GLM_5_3__MLA__KVA, LAT, d[1], QR);
    g.count = 2u;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(qa), g, (const uint16_t*)(uintptr_t)(hr), H, over);
    nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(qn), (const uint16_t*)(uintptr_t)(qa), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__MLA__QA_NORM]), QR, r[AI_Z__GLM_5_3__MLA__EPS], over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(qnr), (const uint16_t*)(uintptr_t)(qn), (const uint16_t*)(uintptr_t)(signs), QR, over);
    ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, AI_Z__GLM_5_3__MLA__QB, q, qnr, d[2], heads * NOPE, QR);
    nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(ckn), (const uint16_t*)(uintptr_t)(kv), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__MLA__KVA_NORM]), LAT, r[AI_Z__GLM_5_3__MLA__EPS], over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(cache + 2u * pos * LAT), (const uint16_t*)(uintptr_t)(ckn), (const uint16_t*)(uintptr_t)(signs), LAT, over);
    /* ⛳ the attention's own scale is 1/√latent and the model's 1/√head, so the absorbed query carries their ratio */
    nn->nn__vector__attention_absorb((uint16_t*)(uintptr_t)(qabs), (const uint16_t*)(uintptr_t)(q), (const uint16_t*)(uintptr_t)(kvb), heads, NOPE, LAT, stride,
                            sqrtf((float)LAT / (float)NOPE), over);
    uint64_t src = cache;
    if (indexed) {
        /* the indexer: this position's key and gate kept, a pool finished when it fills, and past `topk` positions the
           top pools and the filling pool's positions chosen, their latents gathered to attend.
           ⛳ A POSITION'S KEY AND GATE ARE READ ONLY TO FINISH ITS POOL — the pool is scored by its pooled key, and the
           attention reads the latents — so they are kept in a ring of `kpool` rows, the pooled keys a row a pool */
        const uint64_t iq = y + 2u * H, iw = iq + 2u * IH * ID, ik = iw + 2u * IH;
        const uint64_t keys = at[AI_Z__GLM_5_3__IDX__KEYS], gates = at[AI_Z__GLM_5_3__IDX__GATES], pooled = at[AI_Z__GLM_5_3__IDX__POOLED];
        ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, AI_Z__GLM_5_3__IDX__WQB, iq, qnr, id_[0], IH * ID, QR);
        ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, AI_Z__GLM_5_3__IDX__WK, ik, hr, id_[1], ID, H);
        ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, AI_Z__GLM_5_3__IDX__WP, iw, hr, id_[2], IH, H);
        const uint64_t ring = 2u * (pos % KP) * ID;
        ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, AI_Z__GLM_5_3__IDX__GATE, gates + ring, hr, id_[3], ID, H);
        nn->nn__vector__layernorm((uint16_t*)(uintptr_t)(keys + ring), (const uint16_t*)(uintptr_t)(ik),
                               (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__IDX__KNORM_W]), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__IDX__KNORM_B]),
                               ID, 1e-6f, over);
        if (tail == 0u)
            nn->nn__vector__attention_index_pool((uint16_t*)(uintptr_t)(pooled + 2u * (pools - 1u) * ID), (const uint16_t*)(uintptr_t)(keys),
                              (const uint16_t*)(uintptr_t)(gates), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__IDX__APE]), 0u, 1u, ID, KP, over);
        if (sparse) {
            const uint64_t index = at[AI_Z__GLM_5_3__IDX__INDEX];
            nn->nn__vector__attention_index_scores((float*)(uintptr_t)(at[AI_Z__GLM_5_3__IDX__SCORES]), (const uint16_t*)(uintptr_t)(iq), (const uint16_t*)(uintptr_t)(iw),
                                (const uint16_t*)(uintptr_t)(pooled), IH, ID, pools, 1.0f / sqrtf((float)ID));
            nn->nn__vector__attention_index_select((uint32_t*)(uintptr_t)(index), (uint32_t*)(uintptr_t)(index + 4u * (TOPK + KP)),
                                (const float*)(uintptr_t)(at[AI_Z__GLM_5_3__IDX__SCORES]), pools, chosen_pools, KP, pools * KP, tail);
            nn->nn__vector__attention_index_gather((uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__IDX__GATHER]), (const uint16_t*)(uintptr_t)(cache),
                                (const uint32_t*)(uintptr_t)(index), alen, LAT);
            src = at[AI_Z__GLM_5_3__IDX__GATHER];
        }
    }
    /* ⭐ the 64 heads' scores together, the latents read once for all of them (`nn__vector__attention_score`), then each
     *   head's softmax — `nn__vector__attention_scores`' answer, ~6-14x sooner on the MI50 (▶ nn's body) */
    bool grouped = true;
    if (grouped) {
        nn->nn__vector__attention_score((float*)(uintptr_t)at[AI_Z__GLM_5_3__MLA__SCORES], (const uint16_t*)(uintptr_t)(qabs),
                                        (const uint16_t*)(uintptr_t)(src), heads, 1u, LAT, alen);
        nn->nn__matrix__attention_softmax((float*)(uintptr_t)at[AI_Z__GLM_5_3__MLA__SCORES], heads, alen);
    } else
        nn->nn__vector__attention_scores((float*)(uintptr_t)at[AI_Z__GLM_5_3__MLA__SCORES], (const uint16_t*)(uintptr_t)(qabs),
                                (const uint16_t*)(uintptr_t)(src), heads, 1u, LAT, alen);
    nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)(olat), (const float*)(uintptr_t)at[AI_Z__GLM_5_3__MLA__SCORES], (const uint16_t*)(uintptr_t)(src), heads, 1u,
                         LAT, alen, over);
    nn->nn__vector__attention_expand((uint16_t*)(uintptr_t)(vh), (const uint16_t*)(uintptr_t)(olat), (const uint16_t*)(uintptr_t)(kvb), heads, VD, LAT, stride, NOPE, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(vhr), (const uint16_t*)(uintptr_t)(vh), (const uint16_t*)(uintptr_t)(signs), heads * VD, over);
    ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, AI_Z__GLM_5_3__MLA__O, y, vhr, d[3], H, heads * VD);
    const uint64_t f = ai_z__glm_5_3__table__zzpackage_masked(nn, over, table, AI_Z__GLM_5_3__MLA__MASK, y, vhr, 1u, H, heads * VD,
                                                           AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    if (f != 0u) return f;
    return ai_z__glm_5_3__layer__zzprivate_place_group(ctx, nn, over, scratch, streams, y, H, M, tp);
}

/* A swiglu on the card: gate and up in one grouped launch on `x` (rotated), clamped, rotated, down into `out`. */
static inline void ai_z__glm_5_3__layer__zzprivate_swiglu(const nn__dispatcher* nn, unsigned int* over, const uint64_t* at,
                                                       const uint64_t* room, unsigned gate, unsigned up, unsigned down,
                                                       const uint64_t* d, uint64_t x, uint64_t gu, uint64_t signs, uint64_t out,
                                                       uint64_t H, uint64_t I, float limit) {
    nn__matrix_groups g = {};
    ai_z__glm_5_3__table__zzpackage_group(&g, 0u, at, gate, I, d[0], 0u);
    ai_z__glm_5_3__table__zzpackage_group(&g, 1u, at, up, I, d[1], I);
    g.count = 2u;
    const uint64_t act = gu + 4u * I, actr = act + 2u * I;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(gu), g, (const uint16_t*)(uintptr_t)(x), H, over);
    nn->nn__vector__clamp_silu_multiply((uint16_t*)(uintptr_t)(act), (const uint16_t*)(uintptr_t)(gu), 1u, I, limit, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(actr), (const uint16_t*)(uintptr_t)(act), (const uint16_t*)(uintptr_t)(signs), I, over);
    ai_z__glm_5_3__layer__zzprivate_gemv(nn, over, at, room, down, out, actr, d[2], H, I);
}

/* `(ai_z__glm_5_3__mlp streams table)` -> `streams`. The MLP site of a dense layer. */
static uint64_t ai_z__glm_5_3__mlp__zzprivate_row(const sys__heap_node* argv, sys__engine__ctx* ctx, uint64_t row, const uint64_t* tp) {
    uint64_t streams = 0, s_room = 0;
    if (!ai_z__glm_5_3__layer__zzprivate_open(argv, &streams, &s_room)) return SYS__OPCODES__FAULT_TYPE;
    uint64_t at[AI_Z__GLM_5_3__MLP__TABLE], room[AI_Z__GLM_5_3__MLP__TABLE], v[AI_Z__GLM_5_3__MLP__TABLE];
    float r[AI_Z__GLM_5_3__MLP__TABLE];
    if (!ai_z__glm_5_3__table__zzpackage_read(argv[1].args[0], AI_Z__GLM_5_3__MLP__PLANES, AI_Z__GLM_5_3__MLP__EPS, AI_Z__GLM_5_3__MLP__TABLE,
                                           at, room, v, r))
        return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    const uint64_t H = v[AI_Z__GLM_5_3__MLP__HIDDEN], M = v[AI_Z__GLM_5_3__MLP__MULT], I = v[AI_Z__GLM_5_3__MLP__INTER];
    if (!ai_z__glm_5_3__layer__zzprivate_row(&streams, &s_room, row, M * H)) return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    if (H == 0u || M == 0u || M > NN__HYPER__MULT_MAX || I == 0u || H > (1ull << 24) || I > (1ull << 24) || !nn__primitives__fits(M * H, s_room))
        return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    /* scratch, halves after the carry: xin · h · hr · gu · act · actr · y */
    if (room[AI_Z__GLM_5_3__MLP__SCRATCH] < AI_Z__GLM_5_3__CARRY(H) + 2u * (4u * H + 4u * I))
        return AI_Z__GLM_5_3__LAYER__FAULT_ROOM;
    const uint64_t scratch = at[AI_Z__GLM_5_3__MLP__SCRATCH], signs = at[AI_Z__GLM_5_3__MLP__SIGNS];
    const uint64_t xin = scratch + AI_Z__GLM_5_3__CARRY(H), h = xin + 2u * H, hr = h + 2u * H, gu = hr + 2u * H, y = gu + 2u * 4u * I;
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    unsigned int* over = ctx->fault_word;
    ai_z__glm_5_3__layer__zzprivate_collapse(nn, over, at, scratch, streams, xin, h, H, M, v[AI_Z__GLM_5_3__MLP__ITERS],
                                          r[AI_Z__GLM_5_3__MLP__EPS], r[AI_Z__GLM_5_3__MLP__HC_EPS]);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(hr), (const uint16_t*)(uintptr_t)(h), (const uint16_t*)(uintptr_t)(signs), H, over);
    ai_z__glm_5_3__layer__zzprivate_swiglu(nn, over, at, room, AI_Z__GLM_5_3__MLP__GATE, AI_Z__GLM_5_3__MLP__UP, AI_Z__GLM_5_3__MLP__DOWN,
                                        &v[AI_Z__GLM_5_3__MLP__D], hr, gu, signs, y, H, I, r[AI_Z__GLM_5_3__MLP__LIMIT]);
    return ai_z__glm_5_3__layer__zzprivate_place_group(ctx, nn, over, scratch, streams, y, H, M, tp);
}

/* The MoE site's table, for its three card verbs. */
static inline bool ai_z__glm_5_3__layer__zzprivate_moe(uint64_t table, uint64_t* at, uint64_t* room, uint64_t* v, float* r) {
    if (!ai_z__glm_5_3__table__zzpackage_read(table, AI_Z__GLM_5_3__MOE__PLANES, AI_Z__GLM_5_3__MOE__EPS, AI_Z__GLM_5_3__MOE__TABLE, at, room, v, r))
        return false;
    const uint64_t H = v[AI_Z__GLM_5_3__MOE__HIDDEN], M = v[AI_Z__GLM_5_3__MOE__MULT], E = v[AI_Z__GLM_5_3__MOE__EXPERTS];
    const uint64_t K = v[AI_Z__GLM_5_3__MOE__TOP_K], I = v[AI_Z__GLM_5_3__MOE__INTER];
    return H != 0u && M <= NN__HYPER__MULT_MAX && E != 0u && K != 0u && K <= E && K <= AI_Z__GLM_5_3__TOP_K_MAX && I != 0u
        && H <= (1ull << 24) && E <= (1ull << 20) && I <= (1ull << 24)
        && room[AI_Z__GLM_5_3__MOE__SCRATCH] >= AI_Z__GLM_5_3__CARRY(H) + 2u * (2u * H + E + 4u * I + H);
}

/* `(ai_z__glm_5_3__route streams table hand picks [next guess])` -> `hand`. The MoE site to the router: the streams
 * collapsed and normed, the input rotated into the hand, the router's `k` picks into `picks` and their weights after the
 * input — and, given the next MoE layer's table, that layer's router on this input: its likeliest picks into `guess`. */
static sys__heap_node ai_z__glm_5_3__route__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t streams = 0, s_room = 0, hand = 0, h_room = 0;
    if (!ai_z__glm_5_3__layer__zzprivate_open(argv, &streams, &s_room) || !nn__primitives__room(&argv[2], &hand, &h_room)
     || !sys__heap_node__carries_reference(argv[3].dtype) || !sys__node_array__is(argv[3].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_Z__GLM_5_3__MOE__TABLE], room[AI_Z__GLM_5_3__MOE__TABLE], v[AI_Z__GLM_5_3__MOE__TABLE];
    float r[AI_Z__GLM_5_3__MOE__TABLE];
    if (!ai_z__glm_5_3__layer__zzprivate_moe(argv[1].args[0], at, room, v, r)) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__MOE__HIDDEN], M = v[AI_Z__GLM_5_3__MOE__MULT], E = v[AI_Z__GLM_5_3__MOE__EXPERTS];
    const uint64_t K = v[AI_Z__GLM_5_3__MOE__TOP_K];
    if (!nn__primitives__fits(ai_z__glm_5_3__layer__zzprivate_width(M, H), s_room) || !nn__primitives__fits(H + K, h_room)
     || !nn__primitives__fits(E, room[AI_Z__GLM_5_3__MOE__BIAS])
     || !nn__primitives__fits(E * H, room[AI_Z__GLM_5_3__MOE__ROUTER]))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t scratch = at[AI_Z__GLM_5_3__MOE__SCRATCH], xin = scratch + AI_Z__GLM_5_3__CARRY(H), h = xin + 2u * H, logits = h + 2u * H;
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    /* WITH THE NEXT MoE LAYER'S TABLE AND A GUESS AFTER THE PICKS (NN-138): that layer's router on this one's input, its
     *   likeliest picks into the guess, the likeliest first — launched before this layer's own, whose wait covers both */
    uint64_t gat[AI_Z__GLM_5_3__MOE__TABLE], groom[AI_Z__GLM_5_3__MOE__TABLE], gv[AI_Z__GLM_5_3__MOE__TABLE];
    float gr[AI_Z__GLM_5_3__MOE__TABLE];
    const bool guess = argc == 6u;
    const uint64_t glogits = logits + 2u * E, gweights = glogits + 2u * E;
    if (guess) {
        if (!sys__heap_node__carries_reference(argv[4].dtype) || !sys__node_array__is(argv[4].args[0])
         || !sys__heap_node__carries_reference(argv[5].dtype) || !sys__node_array__is(argv[5].args[0]))
            return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
        const uint64_t G = sys__node_array__length(argv[5].args[0]);
        if (!ai_z__glm_5_3__layer__zzprivate_moe(argv[4].args[0], gat, groom, gv, gr) || gv[AI_Z__GLM_5_3__MOE__EXPERTS] != E
         || gv[AI_Z__GLM_5_3__MOE__HIDDEN] != H || G == 0u || G > NN__ROUTED__GUESS_MAX || G > E
         || !nn__primitives__fits(E * H, groom[AI_Z__GLM_5_3__MOE__ROUTER]) || !nn__primitives__fits(E, groom[AI_Z__GLM_5_3__MOE__BIAS])
         || gweights + 2u * G > at[AI_Z__GLM_5_3__MOE__SCRATCH] + room[AI_Z__GLM_5_3__MOE__SCRATCH])
            return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    }
    ai_z__glm_5_3__layer__zzprivate_collapse(nn, over, at, scratch, streams, xin, h, H, M, v[AI_Z__GLM_5_3__MOE__ITERS],
                                          r[AI_Z__GLM_5_3__MOE__EPS], r[AI_Z__GLM_5_3__MOE__HC_EPS]);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(hand), (const uint16_t*)(uintptr_t)(h), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__MOE__SIGNS]), H, over);
    nn->nn__expert__multiply_fp16((uint16_t*)(uintptr_t)(logits), (const uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__MOE__ROUTER]), (const uint16_t*)(uintptr_t)(h), E, H, over);
    if (guess) {
        nn->nn__expert__multiply_fp16((uint16_t*)(uintptr_t)glogits, (const uint16_t*)(uintptr_t)gat[AI_Z__GLM_5_3__MOE__ROUTER],
                                    (const uint16_t*)(uintptr_t)h, E, H, over);
        const uint64_t gf = nn__routed__guess(ctx, nn, argv[5].args[0], gweights, glogits, gat[AI_Z__GLM_5_3__MOE__BIAS],
                                              gr[AI_Z__GLM_5_3__MOE__SCALE], E, sys__node_array__length(argv[5].args[0]),
                                              NN__ROUTED__BIASED);
        if (gf != 0u) return sys__engine__abi__error(gf);
    }
    const uint64_t landed = nn__routed__top_k(ctx, nn, argv[3].args[0], hand + 2u * H, logits, at[AI_Z__GLM_5_3__MOE__BIAS],
                                              r[AI_Z__GLM_5_3__MOE__SCALE], E, K, 0);
    if (landed != 0u) return sys__engine__abi__error(landed);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(ai_z__glm_5_3__shared hand table)` -> `hand`. The shared expert on the hand's input, its answer into the carry — what
 * the card does while the routed experts run elsewhere. */
static sys__heap_node ai_z__glm_5_3__shared__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t hand = 0, h_room = 0;
    if (!nn__primitives__room(&argv[0], &hand, &h_room) || !sys__heap_node__carries_reference(argv[1].dtype)
     || !sys__node_array__is(argv[1].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_Z__GLM_5_3__MOE__TABLE], room[AI_Z__GLM_5_3__MOE__TABLE], v[AI_Z__GLM_5_3__MOE__TABLE];
    float r[AI_Z__GLM_5_3__MOE__TABLE];
    if (!ai_z__glm_5_3__layer__zzprivate_moe(argv[1].args[0], at, room, v, r)) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__MOE__HIDDEN], I = v[AI_Z__GLM_5_3__MOE__INTER];
    if (!nn__primitives__fits(H, h_room)) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t scratch = at[AI_Z__GLM_5_3__MOE__SCRATCH], sh = scratch + AI_Z__GLM_5_3__CARRY_MIX;
    const uint64_t gu = scratch + AI_Z__GLM_5_3__CARRY(H) + 2u * (2u * H + v[AI_Z__GLM_5_3__MOE__EXPERTS]);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    ai_z__glm_5_3__layer__zzprivate_swiglu(nn, ctx->fault_word, at, room, AI_Z__GLM_5_3__MOE__GATE, AI_Z__GLM_5_3__MOE__UP,
                                        AI_Z__GLM_5_3__MOE__DOWN, &v[AI_Z__GLM_5_3__MOE__D], hand, gu, at[AI_Z__GLM_5_3__MOE__SIGNS], sh, H, I,
                                        r[AI_Z__GLM_5_3__MOE__LIMIT]);
    /* the mask on the shared expert's down, on the rotated activation the swiglu left after its gate-up and activation */
    const uint64_t f = ai_z__glm_5_3__table__zzpackage_masked(nn, ctx->fault_word, argv[1].args[0], AI_Z__GLM_5_3__MOE__MASK, sh,
                                                           gu + 6u * I, 1u, H, I, AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(ai_z__glm_5_3__close streams table routed [group sum])` -> `streams`. The routed experts' sum added to the shared
 * expert's, and the streams mixed again with it — under a group, this card's part of the shared expert and its share of
 * the routed (the CPU's sum on one card) summed over the group first. */
static sys__heap_node ai_z__glm_5_3__close__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u && argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t streams = 0, s_room = 0, routed = 0, r_room = 0;
    if (!ai_z__glm_5_3__layer__zzprivate_open(argv, &streams, &s_room) || !nn__primitives__room(&argv[2], &routed, &r_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_Z__GLM_5_3__MOE__TABLE], room[AI_Z__GLM_5_3__MOE__TABLE], v[AI_Z__GLM_5_3__MOE__TABLE];
    float r[AI_Z__GLM_5_3__MOE__TABLE];
    if (!ai_z__glm_5_3__layer__zzprivate_moe(argv[1].args[0], at, room, v, r)) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__MOE__HIDDEN], M = v[AI_Z__GLM_5_3__MOE__MULT];
    if (!nn__primitives__fits(ai_z__glm_5_3__layer__zzprivate_width(M, H), s_room) || !nn__primitives__fits(H, r_room))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t scratch = at[AI_Z__GLM_5_3__MOE__SCRATCH], sh = scratch + AI_Z__GLM_5_3__CARRY_MIX, y = scratch + AI_Z__GLM_5_3__CARRY(H);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    uint64_t tp[3] = {0u, 0u, 0u};
    if (argc == 5u && !ai_z__glm_5_3__layer__zzprivate_tp(argv, 3u, H, tp)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)(y), (const uint16_t*)(uintptr_t)(sh), (const uint16_t*)(uintptr_t)(routed), H, ctx->fault_word);
    const uint64_t f = ai_z__glm_5_3__layer__zzprivate_place_group(ctx, nn, ctx->fault_word, scratch, streams, y, H, M,
                                                                 argc == 5u ? tp : 0);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[0]);
}

/* A card's tier (▶ nn's `nn__expert_tier`): true with `tier` read as layer `layer` reads it where the verb was handed the
 * binding as its last argument (`argv[at]`), false where it was not; `ok` false when it was and holds no tier for this
 * worker. */
static bool ai_z__glm_5_3__experts__zzprivate_tier(const sys__heap_node* argv, unsigned argc, unsigned at, uint64_t layer, nn__expert_tier* tier, bool* ok) {
    *ok = true;
    if (argc <= at) return false;
    *ok = sys__heap_node__carries_reference(argv[at].dtype) && nn__expert_tier__of(argv[at].args[0], layer, tier);
    return *ok;
}

/* The experts table's backing, when it has one: none is `file` zero. False when the cell is there and not a backing. */
static bool ai_z__glm_5_3__experts__zzprivate_backing(uint64_t table, nn__expert__backing* backing) {
    const nn__expert__backing none = {};
    *backing = none;
    if (sys__node_array__length(table) <= AI_Z__GLM_5_3__EXP__BACKING) return true;
    const sys__heap_node n = sys__node_array__borrow(table, AI_Z__GLM_5_3__EXP__BACKING);
    if (n.dtype == SYS__KIND__VALUE_INT && n.args[0] == 0ull) return true;
    return sys__heap_node__carries_reference(n.dtype) && nn__expert__backing_of(n.args[0], backing);
}

/* The routed experts as nn runs them (▶ nn's `nn__routed`), out of an experts table: its shape, its planes' places in a
 * slot, the experts this worker holds, its arithmetic, the clamped SwiGLU's limit, its scratch and its backing. False when
 * the backing cell is not one. */
static bool ai_z__glm_5_3__experts__zzprivate_routed(uint64_t table, const uint64_t* at, const uint64_t* room, const uint64_t* v,
                                                  const float* r, nn__routed* out) {
    const nn__routed none = {};
    *out = none;
    const uint64_t H = v[AI_Z__GLM_5_3__EXP__HIDDEN], K = v[AI_Z__GLM_5_3__EXP__TOP_K];
    out->layer = v[AI_Z__GLM_5_3__EXP__LAYER]; out->type = v[AI_Z__GLM_5_3__EXP__TYPE];
    out->hidden = H; out->inter = v[AI_Z__GLM_5_3__EXP__INTER]; out->experts = v[AI_Z__GLM_5_3__EXP__EXPERTS]; out->top_k = K;
    out->bits = v[AI_Z__GLM_5_3__EXP__D];
    out->up_lut = v[AI_Z__GLM_5_3__EXP__UP_LUT]; out->down = v[AI_Z__GLM_5_3__EXP__DOWN]; out->down_lut = v[AI_Z__GLM_5_3__EXP__DOWN_LUT];
    out->first = v[AI_Z__GLM_5_3__EXP__FIRST]; out->count = v[AI_Z__GLM_5_3__EXP__COUNT];
    /* ⚖ *"two different instructions so at boot time the lisp can decide"*: the table says which arithmetic */
    out->int8_vector = v[AI_Z__GLM_5_3__EXP__INT8] == 3u; out->limit = r[AI_Z__GLM_5_3__EXP__LIMIT];
    out->signs = at[AI_Z__GLM_5_3__EXP__SIGNS]; out->zero = at[AI_Z__GLM_5_3__EXP__ZERO];
    out->scratch = at[AI_Z__GLM_5_3__EXP__SCRATCH]; out->scratch_room = room[AI_Z__GLM_5_3__EXP__SCRATCH];
    out->hand_bytes = AI_Z__GLM_5_3__HAND(H, K); out->picks_at = AI_Z__GLM_5_3__HAND_PICKS(H, K); out->batch = AI_Z__GLM_5_3__EXP__BATCH;
    return ai_z__glm_5_3__experts__zzprivate_backing(table, &out->backing);
}

/* ⭐ THE MASK ON THE ROUTED EXPERTS' DOWNS, for the `n` picks nn just summed into `routed` (▶ `nn__routed__done`: pick
 * `which[i]`, expert `ids[which[i]]`, a number of the layer's): `routed += r · Σ_i w_i (V[expert] · actr_i)`, `w` the hand's
 * weights. The experts and the weights' places go to the mask's scratch — `2n` words — and the dots after them. 0, or the
 * fault to answer with. */
static uint64_t ai_z__glm_5_3__experts__zzprivate_mask_picks(sys__engine__ctx* ctx, const nn__dispatcher* nn, const uint64_t* mk,
                                                          const uint64_t* mroom, const nn__routed* rt, uint64_t hand,
                                                          uint64_t routed, const nn__routed__done* done) {
    const uint64_t H = rt->hidden, I = rt->inter, E = rt->experts, n = done->n;
    const uint64_t w = hand + 2u * H, s = mk[2] + 8u * n;
    if (n > AI_Z__GLM_5_3__TOP_K_MAX || !nn__primitives__fits(H, mroom[0]) || !nn__primitives__fits(E * I, mroom[1]) || mroom[2] < 12u * n)
        return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    uint32_t idx[2u * AI_Z__GLM_5_3__TOP_K_MAX];
    for (uint64_t i = 0u; i < n; ++i) {
        if (done->ids[done->which[i]] >= E) return AI_Z__GLM_5_3__LAYER__FAULT_EXPERT;
        idx[i] = (uint32_t)done->ids[done->which[i]];
        idx[n + i] = (uint32_t)done->which[i];
    }
    if (!sys__memory__write(ctx->family, (void*)(uintptr_t)mk[2], idx, 8u * n)) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    nn->nn__vector__rank_1_dots((float*)(uintptr_t)s, (const uint16_t*)(uintptr_t)mk[1], (const uint32_t*)(uintptr_t)mk[2],
                      (const uint16_t*)(uintptr_t)done->actr, (const uint16_t*)(uintptr_t)w, (const uint32_t*)(uintptr_t)(mk[2] + 4u * n),
                      n, I, I, 0u);
    nn->nn__matrix__rank_1_add((uint16_t*)(uintptr_t)routed, (const uint16_t*)(uintptr_t)mk[0], (const float*)(uintptr_t)s, 1u, n, H, 0u,
                     ctx->fault_word);
    return 0u;
}

/* The routed experts' mask over a chunk's picks (▶ nn's `nn__routed__rows_mask`): a dot each, in the picks' order, spread
 * onto its pick's sum through the down pairs. nn names a pick's expert less the worker's `first`, so `V` is read from
 * that expert's row on. */
typedef struct ai_z__glm_5_3__experts__rows_mask { uint64_t mk[3], mroom[3], H, I, E, first; } ai_z__glm_5_3__experts__rows_mask;
static uint64_t ai_z__glm_5_3__experts__zzprivate_rows_mask(void* model, sys__engine__ctx* ctx, uint64_t P, const uint32_t* expert_of,
                                                         uint64_t actr, uint64_t weights, uint64_t down_pairs, uint64_t sums) {
    const ai_z__glm_5_3__experts__rows_mask* m = (const ai_z__glm_5_3__experts__rows_mask*)model;
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    if (m->first >= m->E || !nn__primitives__fits(m->H, m->mroom[0]) || !nn__primitives__fits(m->E * m->I, m->mroom[1])
     || m->mroom[2] < 8u * P)
        return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
    if (!sys__memory__write(ctx->family, (void*)(uintptr_t)m->mk[2], expert_of, 4u * P)) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    const uint64_t s = m->mk[2] + 4u * P, V = m->mk[1] + 2u * m->first * m->I;
    nn->nn__vector__rank_1_dots((float*)(uintptr_t)s, (const uint16_t*)(uintptr_t)V, (const uint32_t*)(uintptr_t)m->mk[2],
                      (const uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)weights, 0, P, m->I, m->I, 1u);
    nn->nn__matrix__rank_1_spread((float*)(uintptr_t)sums, (const uint16_t*)(uintptr_t)m->mk[0], (const float*)(uintptr_t)s,
                        (const uint32_t*)(uintptr_t)(down_pairs + 4u), P, m->H, 2u);
    return 0u;
}

/* `(ai_z__glm_5_3__experts hand picks table routed [nn__expert_tier | guess next count parts])` -> `routed`:
 * Σ w_j · down_j(swiglu(gate_up_j(x))) over the picks this worker holds, the SwiGLU clamped — as nn runs a position's
 * routed experts (▶ nn's `nn__routed__position`): the ones in memory computed while the rest arrive, a card's tier's picks
 * computed and marked held, and zero where this worker holds none — and the mask added after, where the table carries
 * one. With a guess of the next MoE layer's picks and that layer's table, the guess read ahead (NN-138). */
static sys__heap_node ai_z__glm_5_3__experts__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 5u && argc != 6u && argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    /* WITH 1 AFTER THE TIER, ITS VISIT ALONE (NN-99 ④, ▶ ai_qwen_3's experts): the picks marked and the card waited for,
     *   nothing computed — the sockets start on theirs before this card's experts are queued (glm5.py's `card_visit_first`) */
    const bool visit_only = argc == 6u;
    /* WITH A GUESS, THE NEXT MoE LAYER'S EXPERTS TABLE, A COUNT AND THE PARTS AFTER `routed` (NN-138): this worker's part
     *   of the guess's likeliest experts not in memory read ahead — `count` of them, or 0 as many as the disk reads while a
     *   layer computes, an expert `parts` reads (a part on each socket); with no tier */
    const bool ahead = argc == 8u;
    if (ahead && (!sys__heap_node__carries_reference(argv[4].dtype) || !sys__node_array__is(argv[4].args[0])
               || !sys__heap_node__carries_reference(argv[5].dtype) || !sys__node_array__is(argv[5].args[0])
               || argv[6].dtype != SYS__KIND__VALUE_INT || argv[7].dtype != SYS__KIND__VALUE_INT || argv[7].args[0] == 0u))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (visit_only && (argv[5].dtype != SYS__KIND__VALUE_INT || argv[5].args[0] != 1u))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t hand = 0, h_room = 0, routed = 0, r_room = 0;
    if (!nn__primitives__room(&argv[0], &hand, &h_room) || !nn__primitives__room(&argv[3], &routed, &r_room)
     || !sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !sys__heap_node__carries_reference(argv[2].dtype) || !sys__node_array__is(argv[2].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_Z__GLM_5_3__EXP__TABLE], room[AI_Z__GLM_5_3__EXP__TABLE], v[AI_Z__GLM_5_3__EXP__TABLE];
    float r[AI_Z__GLM_5_3__EXP__TABLE];
    if (!ai_z__glm_5_3__table__zzpackage_read(argv[2].args[0], AI_Z__GLM_5_3__EXP__PLANES, AI_Z__GLM_5_3__EXP__LIMIT, AI_Z__GLM_5_3__EXP__TABLE,
                                           at, room, v, r))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__EXP__HIDDEN], K = v[AI_Z__GLM_5_3__EXP__TOP_K];
    if (K > AI_Z__GLM_5_3__TOP_K_MAX || (v[AI_Z__GLM_5_3__EXP__INT8] != 0u && v[AI_Z__GLM_5_3__EXP__INT8] != 3u) || !nn__primitives__fits(H + K, h_room) || !nn__primitives__fits(H, r_room)
     || !nn__primitives__fits(H, room[AI_Z__GLM_5_3__EXP__ZERO]))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    nn__routed rt;
    if (!ai_z__glm_5_3__experts__zzprivate_routed(argv[2].args[0], at, room, v, r, &rt)) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    uint64_t mk[3], mroom[3];
    bool masked = false;
    if (!ai_z__glm_5_3__table__zzpackage_mask(argv[2].args[0], AI_Z__GLM_5_3__EXP__MASK, mk, mroom, &masked))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    nn__expert_tier tier;
    bool tier_ok = true;
    const bool holds = !ahead && ai_z__glm_5_3__experts__zzprivate_tier(argv, argc, 4u, rt.layer, &tier, &tier_ok);
    if (!tier_ok) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    if (visit_only) {
        if (!holds) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
        const uint64_t f = nn__routed__visit(ctx, &rt, argv[1].args[0], &tier);
        if (f != 0u) return sys__engine__abi__error(f);
        if (!sys__device__completed(ctx->family)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
        return nn_abi__answer__operand(&argv[3]);
    }
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    nn__routed next;
    if (ahead) {
        uint64_t nat[AI_Z__GLM_5_3__EXP__TABLE], nroom[AI_Z__GLM_5_3__EXP__TABLE], nv[AI_Z__GLM_5_3__EXP__TABLE];
        float nr[AI_Z__GLM_5_3__EXP__TABLE];
        if (!ai_z__glm_5_3__table__zzpackage_read(argv[5].args[0], AI_Z__GLM_5_3__EXP__PLANES, AI_Z__GLM_5_3__EXP__LIMIT,
                                                  AI_Z__GLM_5_3__EXP__TABLE, nat, nroom, nv, nr)
         || !ai_z__glm_5_3__experts__zzprivate_routed(argv[5].args[0], nat, nroom, nv, nr, &next))
            return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
        rt.ahead_next = &next; rt.ahead_guess = argv[4].args[0];
        rt.ahead_count = argv[6].args[0]; rt.ahead_parts = argv[7].args[0];
    }
    nn__routed__done done;
    uint64_t f = nn__routed__position(ctx, nn, &rt, hand, argv[1].args[0], holds ? &tier : 0, routed, &done);
    if (f == 0u && masked && done.n != 0u)
        f = ai_z__glm_5_3__experts__zzprivate_mask_picks(ctx, nn, mk, mroom, &rt, hand, routed, &done);
    return f != 0u ? sys__engine__abi__error(f) : nn_abi__answer__operand(&argv[3]);
}

/* ══ THE SITES AT ONE POSITION, AND AS ROWS ═════════════════════════════════════════════════════════════════════════
 * A site verb takes the streams of one position; its `_rows` form takes `n` rows of them, a position each, in order, and
 * runs the same body on each — the attention in position order, since each row's reads the rows before it. */
static sys__heap_node ai_z__glm_5_3__layer__zzprivate_answer(const sys__heap_node* argv, uint64_t fault) {
    return fault != 0u ? sys__engine__abi__error(fault) : nn_abi__answer__operand(&argv[0]);
}
static bool ai_z__glm_5_3__layer__zzprivate_rows(const sys__heap_node* n, uint64_t* rows) {
    if (n->dtype != SYS__KIND__VALUE_INT || n->args[0] == 0u || n->args[0] > AI_Z__GLM_5_3__ROWS_MAX) return false;
    *rows = n->args[0];
    return true;
}

/* A site verb's group, where it was handed one after its `n` operands: 0 without, `tp` with, and false where it is wrong.
 *   The sum's room is checked against `H` where the site knows it (▶ `..._place_group`). */
static bool ai_z__glm_5_3__layer__zzprivate_group(const sys__heap_node* argv, unsigned argc, unsigned n, uint64_t* tp, const uint64_t** use) {
    *use = 0;
    if (argc == n) return true;
    if (argc != n + 2u || !ai_z__glm_5_3__layer__zzprivate_tp(argv, n, 1u, tp)) return false;
    *use = tp;
    return true;
}
/* `(ai_z__glm_5_3__kda streams table [group sum])` -> `streams`. */
static sys__heap_node ai_z__glm_5_3__kda__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u && argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t tp[3]; const uint64_t* use = 0;
    if (!ai_z__glm_5_3__layer__zzprivate_group(argv, argc, 2u, tp, &use)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return ai_z__glm_5_3__layer__zzprivate_answer(argv, ai_z__glm_5_3__kda__zzprivate_row(argv, ctx, 0u, use));
}
/* `(ai_z__glm_5_3__mla streams table pos [group sum])` -> `streams`. */
static sys__heap_node ai_z__glm_5_3__mla__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u && argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[2].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t tp[3]; const uint64_t* use = 0;
    if (!ai_z__glm_5_3__layer__zzprivate_group(argv, argc, 3u, tp, &use)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return ai_z__glm_5_3__layer__zzprivate_answer(argv, ai_z__glm_5_3__mla__zzprivate_row(argv, ctx, argv[2].args[0], 0u, use));
}
/* `(ai_z__glm_5_3__mlp streams table [group sum])` -> `streams`. */
static sys__heap_node ai_z__glm_5_3__mlp__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u && argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t tp[3]; const uint64_t* use = 0;
    if (!ai_z__glm_5_3__layer__zzprivate_group(argv, argc, 2u, tp, &use)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return ai_z__glm_5_3__layer__zzprivate_answer(argv, ai_z__glm_5_3__mlp__zzprivate_row(argv, ctx, 0u, use));
}
/* ══ ⭐⭐ A PROMPT AS ROWS — each site over `n` positions at once ═══════════════════════════════════════════════
 * Row `t` of `streams` is position `first + t`. Every matrix runs ONCE over the chunk, through nn's expert-major GEMM
 * (`nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16`, `nn__expert__rows`) with each row its own pair, so its weights are read once a chunk and not once a row;
 * the collapse, the norms, the rotations, the convolutions and KDA's recurrence are one launch each over every row.
 * What stays a row at a time is MLA's attention — a row attends the rows before it, and the indexer's ring and pools
 * fill in order — and the router's picks, a row's own hand.
 * ⛳ THE `work` BUFFER holds what the chunk's rows need at once: the pairs, each row's weights of the collapse (a record
 * of `AI_Z__GLM_5_3__CARRY_MIX` bytes), and the rows of each step. The table's own scratch keeps what one row needs. */

#define AI_Z__GLM_5_3__ROWS__MIX_FLOATS  (AI_Z__GLM_5_3__CARRY_MIX / 4ull)

/* The next `bytes` of the work buffer, 256-aligned; 0 when it has no room left. */
static inline uint64_t ai_z__glm_5_3__rows__zzprivate_take(uint64_t* next, uint64_t end, uint64_t bytes) {
    const uint64_t at = (*next + 255u) & ~255ull;
    if (at > end || end - at < bytes) return 0u;
    *next = at + bytes;
    return at;
}

/* The chunk's pairs, a row of `x` and a row of `out` each: `n` of `(t, t)`, then `n` of `(t, 2t)` and `n` of `(t, 2t + 1)` —
 * a gate's answer and an up's side by side for each row, as the clamped swiglu reads them. Written on the worker (nn's
 * `nn__expert__pairs_rows`), queued like the site's launches: a copy from the host would wait for every launch before it,
 * at each site of each chunk, and a group's hosts would wait on their cards (NN-115 ④). */
static bool ai_z__glm_5_3__rows__zzprivate_pairs(sys__engine__ctx* ctx, uint64_t pairs, uint64_t n) {
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return false;
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)pairs, n, 1u, 0u, 1u, 0u);
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)(pairs + 8u * n), n, 1u, 0u, 2u, 0u);
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)(pairs + 16u * n), n, 1u, 0u, 2u, 1u);
    return true;
}

/* Every row's site input: its streams collapsed by the site's map — the weights into its record of `mixes` — and normed. */
static inline void ai_z__glm_5_3__rows__zzprivate_collapse(const nn__dispatcher* nn, unsigned int* over, const uint64_t* at,
                                                        uint64_t mixes, uint64_t streams, uint64_t xin, uint64_t h, uint64_t H,
                                                        uint64_t M, uint64_t n, uint64_t iters, float eps, float hc_eps) {
    nn->nn__matrix__attention_hyper_connection_logits((float*)(uintptr_t)mixes + NN__HYPER__MIX(M), (const uint16_t*)(uintptr_t)streams,
                             (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__HC_FN], H, M, eps, n, AI_Z__GLM_5_3__ROWS__MIX_FLOATS);
    nn->nn__matrix__attention_hyper_connection_pre((uint16_t*)(uintptr_t)xin, (float*)(uintptr_t)mixes, (const uint16_t*)(uintptr_t)streams,
                          (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__HC_BASE], (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__HC_SCALE],
                          H, M, iters, hc_eps, n, AI_Z__GLM_5_3__ROWS__MIX_FLOATS, over);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)xin, (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__NORM],
                        H, n, H, H, eps, over);
}

/* Every row's streams mixed again with its output, a row of `y`, by the weights in its record of `mixes`. */
static inline void ai_z__glm_5_3__rows__zzprivate_place(const nn__dispatcher* nn, unsigned int* over, uint64_t mixes, uint64_t streams,
                                                     uint64_t y, uint64_t H, uint64_t M, uint64_t n) {
    nn->nn__matrix__attention_hyper_connection_post((uint16_t*)(uintptr_t)streams, (const uint16_t*)(uintptr_t)streams, (const uint16_t*)(uintptr_t)y,
                           (const float*)(uintptr_t)mixes, H, M, n, AI_Z__GLM_5_3__ROWS__MIX_FLOATS, over);
}

/* The rows' sublayer outputs `y` placed — under a group (`tp`), the group's sum of every card's `n` rows of them, one
 * reduce, as a position's site takes its own (▶ `..._layer__zzprivate_place_group`). 0, or the fault. */
static inline uint64_t ai_z__glm_5_3__rows__zzprivate_place_group(sys__engine__ctx* ctx, const nn__dispatcher* nn, unsigned int* over,
                                                                 uint64_t mixes, uint64_t streams, uint64_t y, uint64_t H,
                                                                 uint64_t M, uint64_t n, const uint64_t* tp) {
    if (tp != 0) {
        if (!nn__primitives__fits(n * H, tp[2])) return AI_Z__GLM_5_3__LAYER__FAULT_TABLE;
        const uint64_t f = nn__partials__reduce_onto(ctx, nn, tp[0], y, tp[1], n * H, 0u);
        if (f != 0u) return f;
        y = tp[1];
    }
    ai_z__glm_5_3__rows__zzprivate_place(nn, over, mixes, streams, y, H, M, n);
    return 0u;
}

/* `out = W x` for every row: a matrix of the table (codes, then scales) over the rows of `x`, `cols` wide. */
static inline void ai_z__glm_5_3__rows__zzprivate_gemm(const nn__dispatcher* nn, unsigned int* over, const uint64_t* at,
                                                    const uint64_t* room, unsigned plane, uint64_t out, uint64_t x, uint64_t pairs,
                                                    uint64_t n, uint64_t d, uint64_t rows, uint64_t cols) {
    nn->nn__expert__rows((uint16_t*)(uintptr_t)out, (const uint8_t*)(uintptr_t)at[plane], room[plane],
                       (const uint8_t*)(uintptr_t)at[plane + 1u], room[plane + 1u], (const uint16_t*)(uintptr_t)x,
                       (const uint32_t*)(uintptr_t)pairs, n, d, rows, cols, over);
}

/* A matrix of the table as entry `i` of a grouped launch over the rows its pairs name. */
static inline void ai_z__glm_5_3__rows__zzprivate_group(nn__expert_groups* g, unsigned i, const uint64_t* at, unsigned plane,
                                                     uint64_t rows, uint64_t d, uint64_t out_at, uint64_t pairs_at, uint64_t pairs) {
    g->codes[i] = at[plane]; g->luts[i] = at[plane + 1u]; g->out_rows[i] = rows; g->d[i] = d;
    g->out_at[i] = out_at; g->pairs_at[i] = pairs_at; g->pairs[i] = pairs;
}

/* A swiglu over every row: gate and up in one grouped launch on `x` (rotated), side by side a row, clamped, rotated, down
 * into `out`. `gu` is `n · 2I` halves, `act` and `actr` `n · I`. */
static inline void ai_z__glm_5_3__rows__zzprivate_swiglu(const nn__dispatcher* nn, unsigned int* over, const uint64_t* at,
                                                      const uint64_t* room, unsigned gate, unsigned up, unsigned down,
                                                      const uint64_t* d, uint64_t x, uint64_t pairs, uint64_t gu, uint64_t act,
                                                      uint64_t actr, uint64_t signs, uint64_t out, uint64_t H, uint64_t I,
                                                      uint64_t n, float limit) {
    nn__expert_groups g = {};
    ai_z__glm_5_3__rows__zzprivate_group(&g, 0u, at, gate, I, d[0], 0u, n, n);
    ai_z__glm_5_3__rows__zzprivate_group(&g, 1u, at, up, I, d[1], 0u, 2u * n, n);
    g.count = 2u;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16((uint16_t*)(uintptr_t)gu, g, (const uint16_t*)(uintptr_t)x, (const uint32_t*)(uintptr_t)pairs, H, over);
    nn->nn__vector__clamp_silu_multiply((uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)gu, n, I, limit, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)actr, (const uint16_t*)(uintptr_t)act, (const uint16_t*)(uintptr_t)signs, n * I, over);
    ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, down, out, actr, pairs, n, d[2], H, I);
}

/* The operands every rows verb shares: the streams, the table, the count and the work buffer at `w`. */
static inline bool ai_z__glm_5_3__rows__zzprivate_open(const sys__heap_node* argv, unsigned c, unsigned w, uint64_t* streams,
                                                    uint64_t* s_room, uint64_t* n, uint64_t* work, uint64_t* w_room) {
    return ai_z__glm_5_3__layer__zzprivate_open(argv, streams, s_room) && ai_z__glm_5_3__layer__zzprivate_rows(&argv[c], n)
        && nn__primitives__room(&argv[w], work, w_room);
}

/* `(ai_z__glm_5_3__kda_rows streams table n work [group sums])` -> `streams`. The KDA site over `n` rows: the six projections
 * one grouped launch, the three convolutions and the recurrence walking the rows in order, a launch each, the gates' second
 * projections and the output projection one launch each — under a group, every card's rows summed before they are placed. */
static sys__heap_node ai_z__glm_5_3__kda_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t streams = 0, s_room = 0, n = 0, work = 0, w_room = 0, tp[3] = {0u, 0u, 0u};
    const uint64_t* group = 0;
    if (!ai_z__glm_5_3__rows__zzprivate_open(argv, 2u, 3u, &streams, &s_room, &n, &work, &w_room)
     || !ai_z__glm_5_3__layer__zzprivate_group(argv, argc, 4u, tp, &group))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_Z__GLM_5_3__KDA__TABLE], room[AI_Z__GLM_5_3__KDA__TABLE], v[AI_Z__GLM_5_3__KDA__TABLE];
    float r[AI_Z__GLM_5_3__KDA__TABLE];
    if (!ai_z__glm_5_3__table__zzpackage_read(argv[1].args[0], AI_Z__GLM_5_3__KDA__PLANES, AI_Z__GLM_5_3__KDA__EPS, AI_Z__GLM_5_3__KDA__TABLE,
                                           at, room, v, r))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__KDA__HIDDEN], M = v[AI_Z__GLM_5_3__KDA__MULT], heads = v[AI_Z__GLM_5_3__KDA__HEADS];
    const uint64_t hd = v[AI_Z__GLM_5_3__KDA__HEAD_DIM], KW = heads * hd;
    const uint64_t* d = &v[AI_Z__GLM_5_3__KDA__D];            /* q k v fa ga b fb gb o */
    if (H == 0u || M == 0u || M > NN__HYPER__MULT_MAX || heads == 0u || hd == 0u || H > (1ull << 24) || KW > (1ull << 24)
     || !nn__primitives__fits(n * M * H, s_room) || room[AI_Z__GLM_5_3__KDA__STATE] < heads * hd * hd * 4u
     || !nn__primitives__fits(9u * KW, room[AI_Z__GLM_5_3__KDA__WINDOW]))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    uint64_t next = work;
    const uint64_t end = work + w_room;
    const uint64_t pairs = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 24u * n);
    const uint64_t mixes = ai_z__glm_5_3__rows__zzprivate_take(&next, end, AI_Z__GLM_5_3__CARRY_MIX * n);
    const uint64_t xin = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t h = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t hr = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    /* the projections, a matrix's rows after another's: q · k · v · f_a · g_a · b */
    const uint64_t proj = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * (3u * KW + 2u * hd + heads));
    const uint64_t conved = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * 3u * KW);
    const uint64_t far = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * hd);
    const uint64_t gar = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * hd);
    const uint64_t fb = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * KW);
    const uint64_t gate = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * KW);
    const uint64_t ko = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * KW);
    const uint64_t kor = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * KW);
    const uint64_t decays = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 4u * n * KW);
    const uint64_t y = xin;                                /* the collapse's input is read once, by the norm */
    if (pairs == 0u || mixes == 0u || xin == 0u || h == 0u || hr == 0u || proj == 0u || conved == 0u || far == 0u || gar == 0u
     || fb == 0u || gate == 0u || ko == 0u || kor == 0u || decays == 0u)
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_ROOM);
    const uint64_t fa = proj + 2u * n * 3u * KW, ga = fa + 2u * n * hd, b = ga + 2u * n * hd;
    const uint64_t signs = at[AI_Z__GLM_5_3__KDA__SIGNS];
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (!ai_z__glm_5_3__rows__zzprivate_pairs(ctx, pairs, n)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;

    ai_z__glm_5_3__rows__zzprivate_collapse(nn, over, at, mixes, streams, xin, h, H, M, n, v[AI_Z__GLM_5_3__KDA__ITERS],
                                         r[AI_Z__GLM_5_3__KDA__EPS], r[AI_Z__GLM_5_3__KDA__HC_EPS]);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)hr, (const uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)signs, n * H, over);
    nn__expert_groups g = {};
    ai_z__glm_5_3__rows__zzprivate_group(&g, 0u, at, AI_Z__GLM_5_3__KDA__Q, KW, d[0], 0u, 0u, n);
    ai_z__glm_5_3__rows__zzprivate_group(&g, 1u, at, AI_Z__GLM_5_3__KDA__K, KW, d[1], n * KW, 0u, n);
    ai_z__glm_5_3__rows__zzprivate_group(&g, 2u, at, AI_Z__GLM_5_3__KDA__V, KW, d[2], 2u * n * KW, 0u, n);
    ai_z__glm_5_3__rows__zzprivate_group(&g, 3u, at, AI_Z__GLM_5_3__KDA__FA, hd, d[3], 3u * n * KW, 0u, n);
    ai_z__glm_5_3__rows__zzprivate_group(&g, 4u, at, AI_Z__GLM_5_3__KDA__GA, hd, d[4], 3u * n * KW + n * hd, 0u, n);
    ai_z__glm_5_3__rows__zzprivate_group(&g, 5u, at, AI_Z__GLM_5_3__KDA__B, heads, d[5], 3u * n * KW + 2u * n * hd, 0u, n);
    g.count = 6u;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16((uint16_t*)(uintptr_t)proj, g, (const uint16_t*)(uintptr_t)hr, (const uint32_t*)(uintptr_t)pairs, H, over);
    const unsigned conv[3] = {AI_Z__GLM_5_3__KDA__Q_CONV, AI_Z__GLM_5_3__KDA__K_CONV, AI_Z__GLM_5_3__KDA__V_CONV};
    for (unsigned i = 0u; i < 3u; ++i)
        nn->nn__deltanet__conv_step_rows((uint16_t*)(uintptr_t)(conved + 2u * i * n * KW), (uint16_t*)(uintptr_t)(at[AI_Z__GLM_5_3__KDA__WINDOW] + 2u * 3u * i * KW),
                                   (const uint16_t*)(uintptr_t)at[conv[i]], (const uint16_t*)(uintptr_t)(proj + 2u * i * n * KW), KW, n, over);
    nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)far, (const uint16_t*)(uintptr_t)fa, (const uint16_t*)(uintptr_t)signs, n * hd, hd, 0u, over);
    nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)gar, (const uint16_t*)(uintptr_t)ga, (const uint16_t*)(uintptr_t)signs, n * hd, hd, 0u, over);
    ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, AI_Z__GLM_5_3__KDA__FB, fb, far, pairs, n, d[6], KW, hd);
    ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, AI_Z__GLM_5_3__KDA__GB, gate, gar, pairs, n, d[7], KW, hd);
    /* every row's decays made once, then the recurrence, which reads each of them at every column of its state */
    nn->nn__matrix__attention_kimi_delta_decays((float*)(uintptr_t)decays, (const uint16_t*)(uintptr_t)fb, (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__KDA__DT_BIAS],
                      (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__KDA__A_LOG], heads, hd, r[AI_Z__GLM_5_3__KDA__LOWER], n);
    nn->nn__matrix__attention_kimi_delta_step_decayed((float*)(uintptr_t)at[AI_Z__GLM_5_3__KDA__STATE], (const uint16_t*)(uintptr_t)conved,
                             (const float*)(uintptr_t)decays, (const uint16_t*)(uintptr_t)b, (const uint16_t*)(uintptr_t)gate,
                             (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__KDA__O_NORM], (uint16_t*)(uintptr_t)ko, heads, hd,
                             r[AI_Z__GLM_5_3__KDA__EPS], n, over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)kor, (const uint16_t*)(uintptr_t)ko, (const uint16_t*)(uintptr_t)signs, n * KW, over);
    ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, AI_Z__GLM_5_3__KDA__O, y, kor, pairs, n, d[8], H, KW);
    uint64_t f = ai_z__glm_5_3__table__zzpackage_masked(nn, over, argv[1].args[0], AI_Z__GLM_5_3__KDA__MASK, y, kor, n, H, KW,
                                                     AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    if (f == 0u) f = ai_z__glm_5_3__rows__zzprivate_place_group(ctx, nn, over, mixes, streams, y, H, M, n, group);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(ai_z__glm_5_3__mla_rows streams table first n work [group sums])` -> `streams`: row `t` is position `first + t`. Every
 * row's projections, norms and latent — written rotated into the cache's rows `first ..` before any row attends — over the
 * chunk at once, and the indexer's projections too; then a row at a time, in order, the indexer's ring and pools and
 * the attention over the cache up to the row's own position; then the output projection over every row — under a group,
 * this card's heads', every card's rows summed before they are placed. */
static sys__heap_node ai_z__glm_5_3__mla_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u && argc != 7u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t streams = 0, s_room = 0, n = 0, work = 0, w_room = 0, tp[3] = {0u, 0u, 0u};
    const uint64_t* group = 0;
    if (argv[2].dtype != SYS__KIND__VALUE_INT || !ai_z__glm_5_3__rows__zzprivate_open(argv, 3u, 4u, &streams, &s_room, &n, &work, &w_room)
     || !ai_z__glm_5_3__layer__zzprivate_group(argv, argc, 5u, tp, &group))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t first = argv[2].args[0];
    uint64_t at[AI_Z__GLM_5_3__IDX__TABLE], room[AI_Z__GLM_5_3__IDX__TABLE], v[AI_Z__GLM_5_3__IDX__TABLE];
    float r[AI_Z__GLM_5_3__IDX__TABLE];
    if (!ai_z__glm_5_3__table__zzpackage_read(argv[1].args[0], AI_Z__GLM_5_3__MLA__PLANES, AI_Z__GLM_5_3__MLA__EPS, AI_Z__GLM_5_3__MLA__TABLE,
                                           at, room, v, r))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__MLA__HIDDEN], M = v[AI_Z__GLM_5_3__MLA__MULT], heads = v[AI_Z__GLM_5_3__MLA__HEADS];
    const uint64_t QR = v[AI_Z__GLM_5_3__MLA__Q_RANK], LAT = v[AI_Z__GLM_5_3__MLA__LATENT], NOPE = v[AI_Z__GLM_5_3__MLA__NOPE];
    const uint64_t VD = v[AI_Z__GLM_5_3__MLA__V_DIM], stride = NOPE + VD, to = first + n;
    const uint64_t* d = &v[AI_Z__GLM_5_3__MLA__D];            /* q_a kv_a q_b o */
    if (H == 0u || M == 0u || M > NN__HYPER__MULT_MAX || heads == 0u || QR == 0u || LAT == 0u || NOPE == 0u || VD == 0u || H > (1ull << 24)
     || heads > (1ull << 12) || LAT > (1ull << 16) || to >= (1ull << 32) || !nn__primitives__fits(n * M * H, s_room)
     || !nn__primitives__fits(heads * stride * LAT, room[AI_Z__GLM_5_3__MLA__KVB]) || !nn__primitives__fits(to * LAT, room[AI_Z__GLM_5_3__MLA__CACHE]))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    /* the indexer, when the table carries it */
    const uint64_t table = argv[1].args[0];
    const bool indexed = sys__node_array__length(table) >= AI_Z__GLM_5_3__IDX__TABLE;
    uint64_t IH = 0u, ID = 0u, KP = 1u, TOPK = 0u, id_[4] = {0u, 0u, 0u, 0u};
    if (indexed) {
        sys__node_array_walk w;
        if (!sys__node_array__walk(table, AI_Z__GLM_5_3__MLA__TABLE, &w)) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
        for (unsigned i = AI_Z__GLM_5_3__MLA__TABLE; i < AI_Z__GLM_5_3__IDX__PLANES; ++i, sys__node_array__next(&w)) {
            const sys__heap_node* p = sys__node_array__walk_cell(&w);
            if (p == 0 || !nn__primitives__room(p, &at[i], &room[i])) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
        }
        uint64_t iv[AI_Z__GLM_5_3__IDX__TABLE - AI_Z__GLM_5_3__IDX__PLANES];
        for (unsigned i = AI_Z__GLM_5_3__IDX__PLANES; i < AI_Z__GLM_5_3__IDX__TABLE; ++i, sys__node_array__next(&w)) {
            const sys__heap_node* p = sys__node_array__walk_cell(&w);
            if (p == 0 || p->dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
            iv[i - AI_Z__GLM_5_3__IDX__PLANES] = p->args[0];
        }
        IH = iv[0]; ID = iv[1]; KP = iv[2]; TOPK = iv[3];
        for (unsigned i = 0u; i < 4u; ++i) id_[i] = iv[4u + i];
        if (IH == 0u || ID == 0u || KP == 0u || TOPK < KP || IH > 1024u || ID > 4096u
         || !nn__primitives__fits(KP * ID, room[AI_Z__GLM_5_3__IDX__KEYS]) || !nn__primitives__fits(KP * ID, room[AI_Z__GLM_5_3__IDX__GATES])
         || !nn__primitives__fits((to / KP + 1u) * ID, room[AI_Z__GLM_5_3__IDX__POOLED]) || room[AI_Z__GLM_5_3__IDX__SCORES] / 4u < to / KP + 1u
         || room[AI_Z__GLM_5_3__IDX__INDEX] / 4u < TOPK + KP || !nn__primitives__fits((TOPK + KP) * LAT, room[AI_Z__GLM_5_3__IDX__GATHER])
         || !nn__primitives__fits(KP * ID, room[AI_Z__GLM_5_3__IDX__APE]))
            return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_ROOM);
    }
    uint64_t next = work;
    const uint64_t end = work + w_room;
    const uint64_t pairs = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 24u * n);
    const uint64_t mixes = ai_z__glm_5_3__rows__zzprivate_take(&next, end, AI_Z__GLM_5_3__CARRY_MIX * n);
    const uint64_t xin = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t h = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t hr = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t qa = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * (QR + LAT));   /* q_a's rows, then kv_a's */
    const uint64_t qn = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * QR);
    const uint64_t qnr = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * QR);
    const uint64_t ckn = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * LAT);
    const uint64_t q = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * heads * NOPE);
    const uint64_t vh = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * heads * VD);
    const uint64_t vhr = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * heads * VD);
    const uint64_t iq = indexed ? ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * IH * ID) : 1u;
    const uint64_t ik = indexed ? ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * ID) : 1u;
    const uint64_t iw = indexed ? ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * IH) : 1u;
    const uint64_t ig = indexed ? ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * ID) : 1u;
    const uint64_t y = xin;
    if (pairs == 0u || mixes == 0u || xin == 0u || h == 0u || hr == 0u || qa == 0u || qn == 0u || qnr == 0u || ckn == 0u || q == 0u
     || vh == 0u || vhr == 0u || iq == 0u || ik == 0u || iw == 0u || ig == 0u)
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_ROOM);
    const uint64_t kv = qa + 2u * n * QR;
    const uint64_t cache = at[AI_Z__GLM_5_3__MLA__CACHE], kvb = at[AI_Z__GLM_5_3__MLA__KVB], signs = at[AI_Z__GLM_5_3__MLA__SIGNS];
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (!ai_z__glm_5_3__rows__zzprivate_pairs(ctx, pairs, n)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;

    ai_z__glm_5_3__rows__zzprivate_collapse(nn, over, at, mixes, streams, xin, h, H, M, n, v[AI_Z__GLM_5_3__MLA__ITERS],
                                         r[AI_Z__GLM_5_3__MLA__EPS], r[AI_Z__GLM_5_3__MLA__HC_EPS]);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)hr, (const uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)signs, n * H, over);
    nn__expert_groups g = {};
    ai_z__glm_5_3__rows__zzprivate_group(&g, 0u, at, AI_Z__GLM_5_3__MLA__QA, QR, d[0], 0u, 0u, n);
    ai_z__glm_5_3__rows__zzprivate_group(&g, 1u, at, AI_Z__GLM_5_3__MLA__KVA, LAT, d[1], n * QR, 0u, n);
    g.count = 2u;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16((uint16_t*)(uintptr_t)qa, g, (const uint16_t*)(uintptr_t)hr, (const uint32_t*)(uintptr_t)pairs, H, over);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)qn, (const uint16_t*)(uintptr_t)qa, (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__MLA__QA_NORM],
                        QR, n, QR, QR, r[AI_Z__GLM_5_3__MLA__EPS], over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)qnr, (const uint16_t*)(uintptr_t)qn, (const uint16_t*)(uintptr_t)signs, n * QR, over);
    ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, AI_Z__GLM_5_3__MLA__QB, q, qnr, pairs, n, d[2], heads * NOPE, QR);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)ckn, (const uint16_t*)(uintptr_t)kv, (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__MLA__KVA_NORM],
                        LAT, n, LAT, LAT, r[AI_Z__GLM_5_3__MLA__EPS], over);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(cache + 2u * first * LAT), (const uint16_t*)(uintptr_t)ckn,
                           (const uint16_t*)(uintptr_t)signs, n * LAT, over);
    if (indexed) {
        ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, AI_Z__GLM_5_3__IDX__WQB, iq, qnr, pairs, n, id_[0], IH * ID, QR);
        ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, AI_Z__GLM_5_3__IDX__WK, ik, hr, pairs, n, id_[1], ID, H);
        ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, AI_Z__GLM_5_3__IDX__WP, iw, hr, pairs, n, id_[2], IH, H);
        ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, AI_Z__GLM_5_3__IDX__GATE, ig, hr, pairs, n, id_[3], ID, H);
    }
    /* ⭐ THE ROWS THAT ATTEND EVERY POSITION BEFORE THEM, AND THE ROWS THAT DO NOT. Up to the indexer's `topk` positions
     *   a row attends the whole cache up to itself, which the latents already written make a causal attention over
     *   the chunk — a launch of every (row, head) for its scores and one for its mix, a block of rows at a time. Past
     *   them a row attends the positions the indexer chooses from the pools finished at it: a block's keys, gates and
     *   pools in order, then its rows' choices and attention a launch each. Whether a row is past them only grows with
     *   its position: the first `dense` rows are the one kind, the rest the other. The indexer's ring and pools are
     *   kept for every row, in order, either way. */
    uint64_t dense = 0u;
    while (dense < n && !(indexed && (first + dense + 1u) / KP > TOPK / KP)) ++dense;
    const uint64_t block = n < AI_Z__GLM_5_3__MLA__ROWS_BLOCK ? n : AI_Z__GLM_5_3__MLA__ROWS_BLOCK;
    const uint64_t qabs_rows = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * block * heads * LAT);
    const uint64_t olat_rows = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * block * heads * LAT);
    const uint64_t p_rows = dense == 0u ? 1u : ai_z__glm_5_3__rows__zzprivate_take(&next, end, 4u * block * heads * (first + dense));
    /* ⛳ a block of the rows past them chooses and attends at once: each row's pools' scores, its positions (its chosen
     *   pools', then its unfinished pool's — `most` at most) and their count, its latents gathered, its scores over them */
    const uint64_t most = TOPK + KP, pmost = (first + n) / KP + 1u, sb = dense < n ? block : 0u;
    const uint64_t iscores = sb == 0u ? 1u : ai_z__glm_5_3__rows__zzprivate_take(&next, end, 4u * sb * pmost);
    const uint64_t irows = sb == 0u ? 1u : ai_z__glm_5_3__rows__zzprivate_take(&next, end, 4u * sb * most);
    const uint64_t icounts = sb == 0u ? 1u : ai_z__glm_5_3__rows__zzprivate_take(&next, end, 4u * sb);
    const uint64_t gathered = sb == 0u ? 1u : ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * sb * most * LAT);
    const uint64_t s_rows = sb == 0u ? 1u : ai_z__glm_5_3__rows__zzprivate_take(&next, end, 4u * sb * heads * most);
    if (qabs_rows == 0u || olat_rows == 0u || p_rows == 0u || iscores == 0u || irows == 0u || icounts == 0u || gathered == 0u
     || s_rows == 0u)
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_ROOM);
    const uint64_t keys = indexed ? at[AI_Z__GLM_5_3__IDX__KEYS] : 0u, gates = indexed ? at[AI_Z__GLM_5_3__IDX__GATES] : 0u;
    const uint64_t pooled = indexed ? at[AI_Z__GLM_5_3__IDX__POOLED] : 0u;
    for (uint64_t t = 0u; t < dense && indexed; ++t) {
        /* ⛳ A POSITION'S KEY AND GATE ARE READ ONLY TO FINISH ITS POOL, so they are kept in a ring of `kpool` rows */
        const uint64_t pos = first + t, len = pos + 1u, ring = 2u * (pos % KP) * ID;
        nn->nn__vector__copy((uint16_t*)(uintptr_t)(gates + ring), (const uint16_t*)(uintptr_t)(ig + 2u * t * ID), ID);
        nn->nn__vector__layernorm((uint16_t*)(uintptr_t)(keys + ring), (const uint16_t*)(uintptr_t)(ik + 2u * t * ID),
                               (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__IDX__KNORM_W], (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__IDX__KNORM_B],
                               ID, 1e-6f, over);
        if (len % KP == 0u)
            nn->nn__vector__attention_index_pool((uint16_t*)(uintptr_t)(pooled + 2u * (len / KP - 1u) * ID), (const uint16_t*)(uintptr_t)keys,
                              (const uint16_t*)(uintptr_t)gates, (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__IDX__APE], 0u, 1u, ID, KP, over);
    }
    for (uint64_t b0 = 0u; b0 < dense; b0 += block) {
        const uint64_t rows = dense - b0 < block ? dense - b0 : block;
        /* ⛳ the attention's own scale is 1/√latent and the model's 1/√head, so the absorbed query carries their ratio */
        nn->nn__matrix__attention_absorb((uint16_t*)(uintptr_t)qabs_rows, (const uint16_t*)(uintptr_t)(q + 2u * b0 * heads * NOPE),
                                     (const uint16_t*)(uintptr_t)kvb, heads, NOPE, LAT, stride, sqrtf((float)LAT / (float)NOPE), rows, over);
        nn->nn__matrix__attention_causal_scores_grouped((float*)(uintptr_t)p_rows, (const uint16_t*)(uintptr_t)qabs_rows, (const uint16_t*)(uintptr_t)cache,
                                                       heads, 1u, LAT, first + b0, rows);
        nn->nn__matrix__attention_causal_softmax((float*)(uintptr_t)p_rows, heads, first + b0, rows);
        nn->nn__matrix__attention_causal_mix((uint16_t*)(uintptr_t)olat_rows, (const float*)(uintptr_t)p_rows, (const uint16_t*)(uintptr_t)cache,
                                    heads, 1u, LAT, first + b0, rows, over);
        nn->nn__matrix__attention_expand((uint16_t*)(uintptr_t)(vh + 2u * b0 * heads * VD), (const uint16_t*)(uintptr_t)olat_rows,
                                     (const uint16_t*)(uintptr_t)kvb, heads, VD, LAT, stride, NOPE, rows, over);
    }
    for (uint64_t b0 = dense; b0 < n; b0 += block) {
        const uint64_t rows = n - b0 < block ? n - b0 : block, len0 = first + b0 + 1u;
        nn->nn__matrix__attention_absorb((uint16_t*)(uintptr_t)qabs_rows, (const uint16_t*)(uintptr_t)(q + 2u * b0 * heads * NOPE),
                                     (const uint16_t*)(uintptr_t)kvb, heads, NOPE, LAT, stride, sqrtf((float)LAT / (float)NOPE), rows, over);
        for (uint64_t u = 0u; u < rows; ++u) {
            /* ⛳ A POSITION'S KEY AND GATE ARE READ ONLY TO FINISH ITS POOL, so they are kept in a ring of `kpool` rows */
            const uint64_t t = b0 + u, pos = first + t, len = pos + 1u, ring = 2u * (pos % KP) * ID;
            nn->nn__vector__copy((uint16_t*)(uintptr_t)(gates + ring), (const uint16_t*)(uintptr_t)(ig + 2u * t * ID), ID);
            nn->nn__vector__layernorm((uint16_t*)(uintptr_t)(keys + ring), (const uint16_t*)(uintptr_t)(ik + 2u * t * ID),
                                   (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__IDX__KNORM_W], (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__IDX__KNORM_B],
                                   ID, 1e-6f, over);
            if (len % KP == 0u)
                nn->nn__vector__attention_index_pool((uint16_t*)(uintptr_t)(pooled + 2u * (len / KP - 1u) * ID), (const uint16_t*)(uintptr_t)keys,
                                  (const uint16_t*)(uintptr_t)gates, (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__IDX__APE], 0u, 1u, ID, KP, over);
        }
        /* every pool a row reads is finished by a row before it or by itself, so the block's rows choose and attend at once */
        nn->nn__matrix__attention_index_scores((float*)(uintptr_t)iscores, pmost, (const uint16_t*)(uintptr_t)(iq + 2u * b0 * IH * ID),
                                 (const uint16_t*)(uintptr_t)(iw + 2u * b0 * IH), (const uint16_t*)(uintptr_t)pooled, IH, ID, len0, KP, rows,
                                 1.0f / sqrtf((float)ID));
        nn->nn__matrix__attention_index_select((uint32_t*)(uintptr_t)irows, most, (uint32_t*)(uintptr_t)icounts, (const float*)(uintptr_t)iscores, pmost,
                                 TOPK / KP, KP, len0, rows, 0u);
        nn->nn__matrix__attention_index_gather((uint16_t*)(uintptr_t)gathered, most * LAT, (const uint16_t*)(uintptr_t)cache, (const uint32_t*)(uintptr_t)irows,
                                 most, (const uint32_t*)(uintptr_t)icounts, most, LAT, rows);
        nn->nn__matrix__attention_score((float*)(uintptr_t)s_rows, heads * most, (const uint16_t*)(uintptr_t)qabs_rows, heads * LAT,
                                             (const uint16_t*)(uintptr_t)gathered, most * LAT, (const uint32_t*)(uintptr_t)icounts, heads, 1u,
                                             LAT, most, rows);
        nn->nn__matrix__attention_softmax_lengths((float*)(uintptr_t)s_rows, heads * most, (const uint32_t*)(uintptr_t)icounts, heads, rows);
        nn->nn__matrix__attention_mix((uint16_t*)(uintptr_t)olat_rows, heads * LAT, (const float*)(uintptr_t)s_rows, heads * most,
                                  (const uint16_t*)(uintptr_t)gathered, most * LAT, (const uint32_t*)(uintptr_t)icounts, heads, 1u, LAT, rows,
                                  over);
        nn->nn__matrix__attention_expand((uint16_t*)(uintptr_t)(vh + 2u * b0 * heads * VD), (const uint16_t*)(uintptr_t)olat_rows,
                                     (const uint16_t*)(uintptr_t)kvb, heads, VD, LAT, stride, NOPE, rows, over);
    }
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)vhr, (const uint16_t*)(uintptr_t)vh, (const uint16_t*)(uintptr_t)signs, n * heads * VD, over);
    ai_z__glm_5_3__rows__zzprivate_gemm(nn, over, at, room, AI_Z__GLM_5_3__MLA__O, y, vhr, pairs, n, d[3], H, heads * VD);
    uint64_t f = ai_z__glm_5_3__table__zzpackage_masked(nn, over, argv[1].args[0], AI_Z__GLM_5_3__MLA__MASK, y, vhr, n, H,
                                                     heads * VD, AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    if (f == 0u) f = ai_z__glm_5_3__rows__zzprivate_place_group(ctx, nn, over, mixes, streams, y, H, M, n, group);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(ai_z__glm_5_3__mlp_rows streams table n work [group sums])` -> `streams`. The dense MLP site over `n` rows — under a
 * group, this card's share of its inner width, every card's rows summed before they are placed. */
static sys__heap_node ai_z__glm_5_3__mlp_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t streams = 0, s_room = 0, n = 0, work = 0, w_room = 0, tp[3] = {0u, 0u, 0u};
    const uint64_t* group = 0;
    if (!ai_z__glm_5_3__rows__zzprivate_open(argv, 2u, 3u, &streams, &s_room, &n, &work, &w_room)
     || !ai_z__glm_5_3__layer__zzprivate_group(argv, argc, 4u, tp, &group))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_Z__GLM_5_3__MLP__TABLE], room[AI_Z__GLM_5_3__MLP__TABLE], v[AI_Z__GLM_5_3__MLP__TABLE];
    float r[AI_Z__GLM_5_3__MLP__TABLE];
    if (!ai_z__glm_5_3__table__zzpackage_read(argv[1].args[0], AI_Z__GLM_5_3__MLP__PLANES, AI_Z__GLM_5_3__MLP__EPS, AI_Z__GLM_5_3__MLP__TABLE,
                                           at, room, v, r))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__MLP__HIDDEN], M = v[AI_Z__GLM_5_3__MLP__MULT], I = v[AI_Z__GLM_5_3__MLP__INTER];
    if (H == 0u || M == 0u || M > NN__HYPER__MULT_MAX || I == 0u || H > (1ull << 24) || I > (1ull << 24) || !nn__primitives__fits(n * M * H, s_room))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    uint64_t next = work;
    const uint64_t end = work + w_room;
    const uint64_t pairs = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 24u * n);
    const uint64_t mixes = ai_z__glm_5_3__rows__zzprivate_take(&next, end, AI_Z__GLM_5_3__CARRY_MIX * n);
    const uint64_t xin = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t h = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t hr = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t gu = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * 2u * I);
    const uint64_t act = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * I);
    const uint64_t actr = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * I);
    const uint64_t y = xin;
    if (pairs == 0u || mixes == 0u || xin == 0u || h == 0u || hr == 0u || gu == 0u || act == 0u || actr == 0u)
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_ROOM);
    const uint64_t signs = at[AI_Z__GLM_5_3__MLP__SIGNS];
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (!ai_z__glm_5_3__rows__zzprivate_pairs(ctx, pairs, n)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    ai_z__glm_5_3__rows__zzprivate_collapse(nn, over, at, mixes, streams, xin, h, H, M, n, v[AI_Z__GLM_5_3__MLP__ITERS],
                                         r[AI_Z__GLM_5_3__MLP__EPS], r[AI_Z__GLM_5_3__MLP__HC_EPS]);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)hr, (const uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)signs, n * H, over);
    ai_z__glm_5_3__rows__zzprivate_swiglu(nn, over, at, room, AI_Z__GLM_5_3__MLP__GATE, AI_Z__GLM_5_3__MLP__UP, AI_Z__GLM_5_3__MLP__DOWN,
                                       &v[AI_Z__GLM_5_3__MLP__D], hr, pairs, gu, act, actr, signs, y, H, I, n, r[AI_Z__GLM_5_3__MLP__LIMIT]);
    const uint64_t f = ai_z__glm_5_3__rows__zzprivate_place_group(ctx, nn, over, mixes, streams, y, H, M, n, group);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(ai_z__glm_5_3__route_rows streams table hands carries n work)` -> `hands`. The MoE site to the router for `n` rows:
 * every row's input collapsed, normed and rotated into its hand row with the router's weights and picks after it, and
 * the shared expert over every row. `carries` keeps what each row's close needs — its weights of the collapse, a record
 * of `AI_Z__GLM_5_3__CARRY_MIX` bytes a row, then the shared expert's rows — so the rows are all routed before any is closed. */
static sys__heap_node ai_z__glm_5_3__route_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t streams = 0, s_room = 0, hands = 0, h_room = 0, carries = 0, c_room = 0, n = 0u, work = 0, w_room = 0;
    if (!ai_z__glm_5_3__rows__zzprivate_open(argv, 4u, 5u, &streams, &s_room, &n, &work, &w_room)
     || !nn__primitives__room(&argv[2], &hands, &h_room) || !nn__primitives__room(&argv[3], &carries, &c_room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_Z__GLM_5_3__MOE__TABLE], room[AI_Z__GLM_5_3__MOE__TABLE], v[AI_Z__GLM_5_3__MOE__TABLE];
    float r[AI_Z__GLM_5_3__MOE__TABLE];
    if (!ai_z__glm_5_3__layer__zzprivate_moe(argv[1].args[0], at, room, v, r)) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__MOE__HIDDEN], M = v[AI_Z__GLM_5_3__MOE__MULT], E = v[AI_Z__GLM_5_3__MOE__EXPERTS];
    const uint64_t K = v[AI_Z__GLM_5_3__MOE__TOP_K], I = v[AI_Z__GLM_5_3__MOE__INTER];
    const uint64_t hand_bytes = AI_Z__GLM_5_3__HAND(H, K);
    /* ⛳ the rows' collapse is the hyper-connection's alone: a plain residual's table (`M` 0) is the one-row verbs' */
    if (M == 0u || K > AI_Z__GLM_5_3__TOP_K_MAX || !nn__primitives__fits(n * M * H, s_room) || h_room / hand_bytes < n
     || c_room / AI_Z__GLM_5_3__CARRY(H) < n || !nn__primitives__fits(E, room[AI_Z__GLM_5_3__MOE__BIAS])
     || !nn__primitives__fits(E * H, room[AI_Z__GLM_5_3__MOE__ROUTER]))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    uint64_t next = work;
    const uint64_t end = work + w_room;
    const uint64_t pairs = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 24u * n);
    const uint64_t xin = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t h = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t hr = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * H);
    const uint64_t gu = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * 2u * I);
    const uint64_t act = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * I);
    const uint64_t actr = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * I);
    const uint64_t logits_rows = ai_z__glm_5_3__rows__zzprivate_take(&next, end, 2u * n * E);
    if (pairs == 0u || xin == 0u || h == 0u || hr == 0u || gu == 0u || act == 0u || actr == 0u || logits_rows == 0u)
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_ROOM);
    const uint64_t mixes = carries, shared = carries + AI_Z__GLM_5_3__CARRY_MIX * n;
    const uint64_t signs = at[AI_Z__GLM_5_3__MOE__SIGNS];
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    if (!ai_z__glm_5_3__rows__zzprivate_pairs(ctx, pairs, n)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    unsigned int* over = ctx->fault_word;
    ai_z__glm_5_3__rows__zzprivate_collapse(nn, over, at, mixes, streams, xin, h, H, M, n, v[AI_Z__GLM_5_3__MOE__ITERS],
                                         r[AI_Z__GLM_5_3__MOE__EPS], r[AI_Z__GLM_5_3__MOE__HC_EPS]);
    nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)hr, (const uint16_t*)(uintptr_t)h, (const uint16_t*)(uintptr_t)signs, n * H, over);
    /* every row into its hand, the router over every row, every row's picks — a launch each for the chunk, each row the
     *   one-row doors' to the bit */
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)hands, hand_bytes / 2u, (const uint16_t*)(uintptr_t)hr, H, H, n);
    nn->nn__expert__multiply_fp16_rows((uint16_t*)(uintptr_t)logits_rows, (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__MOE__ROUTER],
                                     (const uint16_t*)(uintptr_t)h, E, H, n, over);
    nn->nn__matrix__top_k_biased((uint64_t*)(uintptr_t)(hands + AI_Z__GLM_5_3__HAND_PICKS(H, K)), 1ull, hand_bytes / 8u,
                                    (uint16_t*)(uintptr_t)(hands + 2u * H), hand_bytes / 2u, (const uint16_t*)(uintptr_t)logits_rows,
                                    (const uint16_t*)(uintptr_t)at[AI_Z__GLM_5_3__MOE__BIAS], E, K, r[AI_Z__GLM_5_3__MOE__SCALE], n);
    ai_z__glm_5_3__rows__zzprivate_swiglu(nn, over, at, room, AI_Z__GLM_5_3__MOE__GATE, AI_Z__GLM_5_3__MOE__UP, AI_Z__GLM_5_3__MOE__DOWN,
                                       &v[AI_Z__GLM_5_3__MOE__D], hr, pairs, gu, act, actr, signs, shared, H, I, n, r[AI_Z__GLM_5_3__MOE__LIMIT]);
    const uint64_t f = ai_z__glm_5_3__table__zzpackage_masked(nn, over, argv[1].args[0], AI_Z__GLM_5_3__MOE__MASK, shared, actr, n, H, I,
                                                           AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(ai_z__glm_5_3__close_rows streams table routed carries n work [group sums])` -> `streams`. Every row's routed sum (a row
 * of `routed`) added to its shared expert's, and its streams mixed again by the weights its route kept — under a group,
 * every card's rows summed before they are placed: its share of the shared expert's, and the routed sum where it holds one
 * (card 0 the CPUs', the others none). */
static sys__heap_node ai_z__glm_5_3__close_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 6u && argc != 8u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t streams = 0, s_room = 0, routed = 0, r_room = 0, carries = 0, c_room = 0, n = 0u, work = 0, w_room = 0, tp[3] = {0u, 0u, 0u};
    const uint64_t* group = 0;
    if (!ai_z__glm_5_3__rows__zzprivate_open(argv, 4u, 5u, &streams, &s_room, &n, &work, &w_room)
     || !nn__primitives__room(&argv[2], &routed, &r_room) || !nn__primitives__room(&argv[3], &carries, &c_room)
     || !ai_z__glm_5_3__layer__zzprivate_group(argv, argc, 6u, tp, &group))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_Z__GLM_5_3__MOE__TABLE], room[AI_Z__GLM_5_3__MOE__TABLE], v[AI_Z__GLM_5_3__MOE__TABLE];
    float r[AI_Z__GLM_5_3__MOE__TABLE];
    if (!ai_z__glm_5_3__layer__zzprivate_moe(argv[1].args[0], at, room, v, r)) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__MOE__HIDDEN], M = v[AI_Z__GLM_5_3__MOE__MULT];
    if (M == 0u || !nn__primitives__fits(n * M * H, s_room) || !nn__primitives__fits(n * H, r_room) || c_room / AI_Z__GLM_5_3__CARRY(H) < n
     || !nn__primitives__fits(n * H, w_room))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t y = work;
    nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)y, (const uint16_t*)(uintptr_t)(carries + AI_Z__GLM_5_3__CARRY_MIX * n),
                      (const uint16_t*)(uintptr_t)routed, n * H, ctx->fault_word);
    const uint64_t f = ai_z__glm_5_3__rows__zzprivate_place_group(ctx, nn, ctx->fault_word, carries, streams, y, H, M, n, group);
    if (f != 0u) return sys__engine__abi__error(f);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(ai_z__glm_5_3__experts_rows hands table routed n [nn__expert_tier])` -> `routed`: for each of `n` hand rows, Σ w_j · down_j(swiglu(
 * gate_up_j(x))) over its picks this worker holds, a row of `routed` each — as nn runs a chunk's routed experts (▶ nn's
 * `nn__routed__rows`): EXPERT-MAJOR, each held expert the chunk used run once over every row that picked it, each pick's
 * down in a sum of its own and the rows added in pick order, whatever order the experts ran in. */
static sys__heap_node ai_z__glm_5_3__experts_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u && argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t hands = 0, h_room = 0, routed = 0, r_room = 0, n = 0u;
    if (!nn__primitives__room(&argv[0], &hands, &h_room) || !nn__primitives__room(&argv[2], &routed, &r_room)
     || !sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !ai_z__glm_5_3__layer__zzprivate_rows(&argv[3], &n))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    uint64_t at[AI_Z__GLM_5_3__EXP__TABLE], room[AI_Z__GLM_5_3__EXP__TABLE], v[AI_Z__GLM_5_3__EXP__TABLE];
    float r[AI_Z__GLM_5_3__EXP__TABLE];
    if (!ai_z__glm_5_3__table__zzpackage_read(argv[1].args[0], AI_Z__GLM_5_3__EXP__PLANES, AI_Z__GLM_5_3__EXP__LIMIT, AI_Z__GLM_5_3__EXP__TABLE,
                                           at, room, v, r))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const uint64_t H = v[AI_Z__GLM_5_3__EXP__HIDDEN], K = v[AI_Z__GLM_5_3__EXP__TOP_K];
    if (K > AI_Z__GLM_5_3__TOP_K_MAX || (v[AI_Z__GLM_5_3__EXP__INT8] != 0u && v[AI_Z__GLM_5_3__EXP__INT8] != 3u) || h_room / AI_Z__GLM_5_3__HAND(H, K) < n
     || !nn__primitives__fits(n * H, r_room))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    nn__routed rt;
    if (!ai_z__glm_5_3__experts__zzprivate_routed(argv[1].args[0], at, room, v, r, &rt)) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    ai_z__glm_5_3__experts__rows_mask mask = {};
    bool masked = false;
    if (!ai_z__glm_5_3__table__zzpackage_mask(argv[1].args[0], AI_Z__GLM_5_3__EXP__MASK, mask.mk, mask.mroom, &masked))
        return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    mask.H = H; mask.I = rt.inter; mask.E = rt.experts; mask.first = rt.first;
    nn__expert_tier tier;
    bool tier_ok = true;
    const bool holds = ai_z__glm_5_3__experts__zzprivate_tier(argv, argc, 4u, rt.layer, &tier, &tier_ok);
    if (!tier_ok) return sys__engine__abi__error(AI_Z__GLM_5_3__LAYER__FAULT_TABLE);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t f = nn__routed__rows(ctx, nn, &rt, hands, n, holds ? &tier : 0, routed,
                                        masked ? ai_z__glm_5_3__experts__zzprivate_rows_mask : 0, &mask);
    return f != 0u ? sys__engine__abi__error(f) : nn_abi__answer__operand(&argv[2]);
}

SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__kda__zzabi_adapter,     ai_z__glm_5_3__kda__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__mla__zzabi_adapter,     ai_z__glm_5_3__mla__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__mlp__zzabi_adapter,     ai_z__glm_5_3__mlp__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__route__zzabi_adapter,   ai_z__glm_5_3__route__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__shared__zzabi_adapter,  ai_z__glm_5_3__shared__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__close__zzabi_adapter,   ai_z__glm_5_3__close__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__experts__zzabi_adapter, ai_z__glm_5_3__experts__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__kda_rows__zzabi_adapter,     ai_z__glm_5_3__kda_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__mla_rows__zzabi_adapter,     ai_z__glm_5_3__mla_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__mlp_rows__zzabi_adapter,     ai_z__glm_5_3__mlp_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__route_rows__zzabi_adapter,   ai_z__glm_5_3__route_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__close_rows__zzabi_adapter,   ai_z__glm_5_3__close_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_z__glm_5_3__experts_rows__zzabi_adapter, ai_z__glm_5_3__experts_rows__zzabi_apply)

#endif /* SILVANN__PACKAGES_AI_Z__GLM_5_3_CPU_OPCODES_LAYER__ABI_CUH */
