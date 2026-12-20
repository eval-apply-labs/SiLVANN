#ifndef SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_OPCODES_LAYER__ABI_CUH
#define SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_OPCODES_LAYER__ABI_CUH
/* ══ ERNIE 5.5's LAYER, IN TWO VERBS AROUND ITS EXPERTS ═════════════════════════════════════════════════════════════
 * `before_experts` runs the attention site and the experts' site up to the router — the handed input and the picks; the experts
 * run where the program sends them; `after_experts` takes their sum back through the latent's norm and map, adds the
 * shared expert's answer and mixes the streams. `dense_layer` is a layer with a dense MLP in the experts' place, and
 * `head` the streams into the logits; each of the three has a form over a chunk of a prompt's positions. Every step is
 * one of nn's doors. ▶ `contracts/objects/layer.cuh`. */

#include <math.h>
#include "../../../nn/cpu/doors.cuh"            /* nn's doors, a buffer's room, a plane table */
#include "../../../nn/cpu/routed__header.cuh"   /* the router's top-k, as nn writes a position's picks */

/* What a verb holds while it runs: the three tables read, the shape, and the scratch it takes its parts from. */
typedef struct ai_baidu__ernie_5_5__layer__site {
    const nn__dispatcher* nn;
    unsigned int* over;
    uint64_t layer[AI_BAIDU__ERNIE_5_5__LAYER__TABLE], layer_room[AI_BAIDU__ERNIE_5_5__LAYER__TABLE];
    uint64_t layer_v[AI_BAIDU__ERNIE_5_5__LAYER__TABLE];
    uint64_t state[AI_BAIDU__ERNIE_5_5__STATE__TABLE], state_room[AI_BAIDU__ERNIE_5_5__STATE__TABLE];
    uint64_t work[AI_BAIDU__ERNIE_5_5__WORK__TABLE], work_room[AI_BAIDU__ERNIE_5_5__WORK__TABLE];
    uint64_t work_v[AI_BAIDU__ERNIE_5_5__WORK__TABLE];
    float work_r[AI_BAIDU__ERNIE_5_5__WORK__TABLE];
    uint64_t hidden, streams, latent, inner, experts, top_k;
    bool sparse;
    float epsilon;
    uint64_t next, end;                     /* the scratch: where the next part begins, and where the buffer ends */
    bool short_of_scratch;
} ai_baidu__ernie_5_5__layer__site;

#define AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(name) s->work[AI_BAIDU__ERNIE_5_5__WORK__##name]
#define AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(name) s->work_v[AI_BAIDU__ERNIE_5_5__WORK__##name]
#define AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(name) s->layer[AI_BAIDU__ERNIE_5_5__LAYER__##name]

/* `halves` halves of the scratch; past its end the site is marked short and the part is the scratch's start. */
static inline uint64_t ai_baidu__ernie_5_5__layer__zzprivate_take(ai_baidu__ernie_5_5__layer__site* s, uint64_t halves) {
    const uint64_t at = s->next, bytes = (2ull * halves + 15ull) & ~15ull;
    if (bytes > s->end - s->next) {
        s->short_of_scratch = true;
        return s->work[AI_BAIDU__ERNIE_5_5__WORK__SCRATCH];
    }
    s->next += bytes;
    return at;
}

/* The work's table into `s`, the model's shape checked. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_read_work(uint64_t table, sys__engine__ctx* ctx, ai_baidu__ernie_5_5__layer__site* s) {
    if (!nn__primitives__table(table, AI_BAIDU__ERNIE_5_5__WORK__PLANES, AI_BAIDU__ERNIE_5_5__WORK__REALS, AI_BAIDU__ERNIE_5_5__WORK__TABLE,
                               s->work, s->work_room, s->work_v, s->work_r))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t H = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HIDDEN), M = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(STREAMS_COUNT);
    const uint64_t most = 1ull << 20;
    if (H == 0u || H > most || M == 0u || M > NN__HYPER__MULT_MAX
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEADS) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEADS) > 4096u
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEAD_WIDTH) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEAD_WIDTH) > most
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(ROPE) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(ROPE) % 2u != 0u
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(ROPE) > AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEAD_WIDTH)
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(QUERY_RANK) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(QUERY_RANK) > most
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(OUTPUT_RANK) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(OUTPUT_RANK) > most
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(GROUPS) == 0u
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEADS) % AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(GROUPS) != 0u
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(WINDOW) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(WINDOW) > most
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(RATIO) < AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(WINDOW)
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(RATIO) > most || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(CONTEXT) == 0u
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(CONTEXT) > (1ull << 32)
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_HEADS) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_HEADS) > 4096u
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_PLAIN) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_PLAIN) > most
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_VALUE) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_VALUE) > most
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_LATENT) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_LATENT) > most
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SELECTED) > most
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(EXPERTS) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(EXPERTS) > most
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(TOP_K) == 0u
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(TOP_K) > AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(EXPERTS)
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(TOP_K) > AI_BAIDU__ERNIE_5_5__HAND__WEIGHTS
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(TOP_K) > NN__VECTOR__ROUTER_K_MAX
     || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(LATENT) == 0u || AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(LATENT) > most
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__STREAMS] < 4ull * M * H
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__ATTENTION_MIX] < AI_BAIDU__ERNIE_5_5__MIX_BYTES
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__EXPERTS_MIX] < AI_BAIDU__ERNIE_5_5__MIX_BYTES
     || !nn__primitives__fits(AI_BAIDU__ERNIE_5_5__HAND__HALVES(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(LATENT)), s->work_room[AI_BAIDU__ERNIE_5_5__WORK__HAND])
     || !nn__primitives__fits(H, s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SHARED])
     || !nn__primitives__fits(512u, s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SIGNS])
     || !nn__primitives__fits(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEAD_WIDTH), s->work_room[AI_BAIDU__ERNIE_5_5__WORK__ONES]))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    s->hidden = H; s->streams = M;
    s->latent = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(LATENT);
    s->experts = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(EXPERTS); s->top_k = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(TOP_K);
    s->epsilon = s->work_r[AI_BAIDU__ERNIE_5_5__WORK__EPSILON];
    s->next = s->work[AI_BAIDU__ERNIE_5_5__WORK__SCRATCH];
    s->end = s->next + s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCRATCH];
    s->short_of_scratch = false;
    s->nn = nn__dispatcher__for(ctx);
    if (s->nn == 0) return NN__PRIMITIVES__FAULT_NO_DEVICE;
    s->over = ctx->fault_word;
    return 0u;
}

/* The three tables — `argv[0 … 2]` the layer's, its state's, the work's — into `s`. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_read(const sys__heap_node* argv, sys__engine__ctx* ctx, ai_baidu__ernie_5_5__layer__site* s) {
    for (unsigned a = 0u; a < 3u; ++a)
        if (!sys__heap_node__carries_reference(argv[a].dtype) || !sys__node_array__is(argv[a].args[0])) return SYS__OPCODES__FAULT_TYPE;
    float none[AI_BAIDU__ERNIE_5_5__LAYER__TABLE];
    uint64_t no_integers[AI_BAIDU__ERNIE_5_5__STATE__TABLE];
    if (!nn__primitives__table(argv[0].args[0], AI_BAIDU__ERNIE_5_5__LAYER__PLANES, AI_BAIDU__ERNIE_5_5__LAYER__TABLE, AI_BAIDU__ERNIE_5_5__LAYER__TABLE,
                               s->layer, s->layer_room, s->layer_v, none)
     || !nn__primitives__table(argv[1].args[0], AI_BAIDU__ERNIE_5_5__STATE__TABLE, AI_BAIDU__ERNIE_5_5__STATE__TABLE, AI_BAIDU__ERNIE_5_5__STATE__TABLE,
                               s->state, s->state_room, no_integers, none))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_read_work(argv[2].args[0], ctx, s);
    if (fault != 0u) return fault;
    s->sparse = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__SPARSE] == 1u;
    s->inner = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INNER];
    if (s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__SPARSE] > 1u || s->inner == 0u || s->inner > (1ull << 20))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    return 0u;
}

/* Matrix `m` of the layer's table times `x` (`cols` halves, rotated), `rows` answers into `out`. */
static void ai_baidu__ernie_5_5__layer__zzprivate_times(const ai_baidu__ernie_5_5__layer__site* s, unsigned m, uint64_t x, uint64_t out,
                                                        uint64_t rows, uint64_t cols) {
    s->nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(out), (const uint8_t*)(uintptr_t)s->layer[2u * m],
                              s->layer_room[2u * m], (const uint8_t*)(uintptr_t)s->layer[2u * m + 1u], s->layer_room[2u * m + 1u],
                              (uint16_t*)(uintptr_t)(x), s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__BITS + m], rows, cols, s->over);
}

/* The matrix at cells `cell` and `cell + 1` of the layer's table, `bits` wide, times `x` (`cols` halves, rotated). */
static void ai_baidu__ernie_5_5__layer__zzprivate_times_at(const ai_baidu__ernie_5_5__layer__site* s, unsigned cell, uint64_t bits, uint64_t x,
                                                           uint64_t out, uint64_t rows, uint64_t cols) {
    s->nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(out), (const uint8_t*)(uintptr_t)s->layer[cell],
                              s->layer_room[cell], (const uint8_t*)(uintptr_t)s->layer[cell + 1u], s->layer_room[cell + 1u],
                              (uint16_t*)(uintptr_t)(x), bits, rows, cols, s->over);
}

/* Matrices `first` and `second` times one `x` in one launch: `first`'s `rows_first` answers, then `second`'s. */
static void ai_baidu__ernie_5_5__layer__zzprivate_times_two(const ai_baidu__ernie_5_5__layer__site* s, unsigned first, uint64_t rows_first,
                                                            unsigned second, uint64_t rows_second, uint64_t x, uint64_t out, uint64_t cols) {
    nn__matrix_groups g = {};
    g.codes[0] = s->layer[2u * first]; g.luts[0] = s->layer[2u * first + 1u]; g.rows[0] = rows_first;
    g.d[0] = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__BITS + first]; g.out_at[0] = 0u;
    g.codes[1] = s->layer[2u * second]; g.luts[1] = s->layer[2u * second + 1u]; g.rows[1] = rows_second;
    g.d[1] = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__BITS + second]; g.out_at[1] = rows_first;
    g.count = 2u;
    s->nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(out), g, (uint16_t*)(uintptr_t)(x), cols, s->over);
}

static inline void ai_baidu__ernie_5_5__layer__zzprivate_rotate(const ai_baidu__ernie_5_5__layer__site* s, uint64_t out, uint64_t in, uint64_t length) {
    s->nn->nn__vector__hadamard_rotate((uint16_t*)(uintptr_t)(out), (uint16_t*)(uintptr_t)(in),
                                     (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SIGNS)), length, s->over);
}

/* A site's input: its mix of the streams written into `mix` from the map, the base and the scales at `map`, `map + 1`
 * and `map + 2` of `cells`; the streams collapsed by that mix's `pre` into `collapsed` (floats), normed by `norm` into
 * `out` (halves). */
static void ai_baidu__ernie_5_5__layer__zzprivate_collapse(const ai_baidu__ernie_5_5__layer__site* s, const uint64_t* cells, unsigned map,
                                                           uint64_t norm, uint64_t mix, uint64_t collapsed, uint64_t out) {
    const uint64_t H = s->hidden, M = s->streams, streams = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(STREAMS);
    s->nn->nn__vector__attention_hyper_connection_logits_fp32((float*)(uintptr_t)(mix) + NN__HYPER__MIX(M), (float*)(uintptr_t)(streams),
                             (uint16_t*)(uintptr_t)(cells[map]), H, M, s->epsilon);
    s->nn->nn__vector__attention_hyper_connection_pre_fp32((float*)(uintptr_t)(collapsed), (float*)(uintptr_t)(mix),
                          (float*)(uintptr_t)(streams), (uint16_t*)(uintptr_t)(cells[map + 1u]),
                          (uint16_t*)(uintptr_t)(cells[map + 2u]), H, M, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(MIX_ITERATIONS),
                          s->work_r[AI_BAIDU__ERNIE_5_5__WORK__MIX_EPSILON]);
    s->nn->nn__vector__rmsnorm_fp32_fp16_fp16((uint16_t*)(uintptr_t)(out), (float*)(uintptr_t)(collapsed),
                        (uint16_t*)(uintptr_t)(norm), H, s->epsilon, s->over);
}

/* The streams mixed with a site's answer `y` by the site's `mix`. */
static void ai_baidu__ernie_5_5__layer__zzprivate_post(const ai_baidu__ernie_5_5__layer__site* s, uint64_t y, uint64_t mix) {
    const uint64_t streams = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(STREAMS);
    s->nn->nn__vector__attention_hyper_connection_post_fp32((float*)(uintptr_t)(streams), (float*)(uintptr_t)(streams),
                           (uint16_t*)(uintptr_t)(y), (float*)(uintptr_t)(mix), s->hidden, s->streams);
}

/* A map's three cells big enough for the streams' mix, and a norm's for the model's width. */
static bool ai_baidu__ernie_5_5__layer__zzprivate_mix_fits(const ai_baidu__ernie_5_5__layer__site* s, const uint64_t* room, unsigned map, uint64_t norm_room) {
    const uint64_t rows = NN__HYPER__MIX(s->streams);
    return nn__primitives__fits(rows * s->streams * s->hidden, room[map]) && nn__primitives__fits(rows, room[map + 1u])
        && nn__primitives__fits(3u, room[map + 2u]) && nn__primitives__fits(s->hidden, norm_room);
}

/* ⭐ COMPRESSED ATTENTION at `pos`, from the site's input rotated `hr` into `y` (the model's width). */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_compressed(ai_baidu__ernie_5_5__layer__site* s, uint64_t hr, uint64_t pos, uint64_t y) {
    const nn__dispatcher* nn = s->nn;
    const uint64_t H = s->hidden, heads = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEADS), HD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEAD_WIDTH);
    const uint64_t RD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(ROPE), QR = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(QUERY_RANK);
    const uint64_t OR = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(OUTPUT_RANK), G = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(GROUPS);
    const uint64_t W = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(WINDOW), R = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(RATIO);
    const uint64_t QW = heads * HD, GW = QW / G, ON = G * OR;
    const uint64_t len = pos + 1u < W ? pos + 1u : W, latents = (pos + 1u) / R, attend = len + latents;
    const uint64_t cache = s->state[AI_BAIDU__ERNIE_5_5__STATE__CACHE], group = s->state[AI_BAIDU__ERNIE_5_5__STATE__GROUP];
    const uint64_t scores = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SCORES), tail = 2u * (HD - RD);
    const uint64_t angles = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(ANGLES), turn = angles + 4u * pos * RD;
    const unsigned groups_matrix = AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT_GROUPS;
    if (!nn__primitives__fits((W + latents) * HD, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__CACHE])
     || !nn__primitives__fits(2u * R * HD, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__GROUP])
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__ANGLES] < 4u * (pos + 1u) * RD
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES] < 4u * heads * (attend > heads ? attend : heads))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    if (!nn__primitives__fits(QR, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__QUERY_NORM])
     || !nn__primitives__fits(HD, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE_NORM])
     || !nn__primitives__fits(heads, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__SINK])
     || s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__HEAD_MIX] < 4u * heads * heads
     || !nn__primitives__fits(HD, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_NORM])
     || !nn__primitives__fits(R * HD, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_PLACES])
     || s->layer_room[2u * groups_matrix] % ON != 0u || s->layer_room[2u * groups_matrix + 1u] < 2u * ON)
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t down = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QR + HD), key_value = down + 2u * QR;
    const uint64_t rank = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QR), rank_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QR);
    const uint64_t up = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QW + ON), gate = up + 2u * QW;
    const uint64_t query = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QW), attended = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QW);
    const uint64_t mixed = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QW), mixed_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QW);
    const uint64_t grouped = ai_baidu__ernie_5_5__layer__zzprivate_take(s, ON), grouped_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, ON);
    const uint64_t pooled_from = ai_baidu__ernie_5_5__layer__zzprivate_take(s, 2u * HD), pooled = ai_baidu__ernie_5_5__layer__zzprivate_take(s, HD);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;

    /* the query's rank and the position's latent from the input; the rank normed; every head's query and the output
     * gate's logits from it; each head's query normed by its own size */
    ai_baidu__ernie_5_5__layer__zzprivate_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__QUERY_DOWN, QR, AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE, HD, hr, down, H);
    nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(rank), (uint16_t*)(uintptr_t)(down),
                   (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(QUERY_NORM)), QR, s->epsilon, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, rank_rotated, rank, QR);
    ai_baidu__ernie_5_5__layer__zzprivate_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__QUERY_UP, QW, AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT_GATE, ON, rank_rotated, up, QR);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(query), (uint16_t*)(uintptr_t)(up),
                   (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(ONES)), HD, heads, HD, HD, s->epsilon, s->over);
    /* the position's row of the ring: the latent normed, its tail turned — the key and the value of every head */
    const uint64_t row = cache + 2u * (pos % W) * HD;
    nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(row), (uint16_t*)(uintptr_t)(key_value),
                   (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(KEY_VALUE_NORM)), HD, s->epsilon, s->over);
    nn->nn__vector__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(row + tail), (uint16_t*)(uintptr_t)(row + tail),
                            (float*)(uintptr_t)(turn), 1u, HD, RD, 0u, s->over);
    nn->nn__vector__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(query + tail), (uint16_t*)(uintptr_t)(query + tail),
                            (float*)(uintptr_t)(turn), heads, HD, RD, 0u, s->over);
    /* the compressor: the position's latent and gate into the group being filled; the group pooled when it completes —
     * a softmax of the gates and the places' bias a channel — normed, its tail turned at the group's first position, and
     * written after the ring */
    {
        const uint64_t slot = pos % R;
        ai_baidu__ernie_5_5__layer__zzprivate_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_KEY_VALUE, HD, AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_GATE, HD,
                                                        hr, pooled_from, H);
        nn->nn__vector__copy((uint16_t*)(uintptr_t)(group + 2u * slot * HD), (uint16_t*)(uintptr_t)(pooled_from), HD);
        nn->nn__vector__copy((uint16_t*)(uintptr_t)(group + 2u * (R + slot) * HD), (uint16_t*)(uintptr_t)(pooled_from + 2u * HD), HD);
        if (slot + 1u == R) {
            const uint64_t latent = cache + 2u * (W + pos / R) * HD, first = pos + 1u - R;
            nn->nn__vector__attention_index_pool((uint16_t*)(uintptr_t)(pooled), (uint16_t*)(uintptr_t)(group),
                              (uint16_t*)(uintptr_t)(group + 2u * R * HD),
                              (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(COMPRESSOR_PLACES)), 0u, 1u, HD, R, s->over);
            nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(latent), (uint16_t*)(uintptr_t)(pooled),
                           (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(COMPRESSOR_NORM)), HD, s->epsilon, s->over);
            nn->nn__vector__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(latent + tail), (uint16_t*)(uintptr_t)(latent + tail),
                                    (float*)(uintptr_t)(angles + 4u * first * RD), 1u, HD, RD, 0u, s->over);
        }
    }
    /* every head over the ring's rows and the pooled latents after them, with its sink; the heads mixed; the tails
     * turned back */
    nn->nn__vector__attention_score((float*)(uintptr_t)(scores), (uint16_t*)(uintptr_t)(query),
                          (uint16_t*)(uintptr_t)(cache), heads, 1u, HD, attend);
    nn->nn__vector__attention_softmax_sink((float*)(uintptr_t)(scores), (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(SINK)),
                                 heads, attend);
    nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)(attended), (float*)(uintptr_t)(scores),
                        (uint16_t*)(uintptr_t)(cache), heads, 1u, HD, attend, s->over);
    nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)(mixed), (float*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(HEAD_MIX)),
                        (uint16_t*)(uintptr_t)(attended), heads, 1u, HD, heads, s->over);
    nn->nn__vector__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(mixed + tail), (uint16_t*)(uintptr_t)(mixed + tail),
                            (float*)(uintptr_t)(turn), heads, HD, RD, 1u, s->over);
    /* the output, low-rank in groups: group `j`'s heads through its own `OR` rows of one record of `G · OR` rows; the
     * groups' answers gated, then through the output's second map */
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, mixed_rotated, mixed, QW);
    const uint64_t codes = s->layer[2u * groups_matrix], scales = s->layer[2u * groups_matrix + 1u];
    const uint64_t row_bytes = s->layer_room[2u * groups_matrix] / ON;
    for (uint64_t j = 0u; j < G; ++j)
        nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(grouped + 2u * j * OR), (const uint8_t*)(uintptr_t)(codes + j * OR * row_bytes),
                               OR * row_bytes, (const uint8_t*)(uintptr_t)(scales + 2u * j * OR), 2u * OR,
                               (uint16_t*)(uintptr_t)(mixed_rotated + 2u * j * GW), s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__BITS + groups_matrix],
                               OR, GW, s->over);
    nn->nn__vector__gate_sigmoid((uint16_t*)(uintptr_t)(grouped), (uint16_t*)(uintptr_t)(grouped),
                       (uint16_t*)(uintptr_t)(gate), ON, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, grouped_rotated, grouped, ON);
    ai_baidu__ernie_5_5__layer__zzprivate_times(s, AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT, grouped_rotated, y, H, ON);
    return 0u;
}

/* ⭐ SPARSE ATTENTION at `pos`, from the site's input rotated `hr` into `y` (the model's width). */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_sparse(ai_baidu__ernie_5_5__layer__site* s, uint64_t hr, uint64_t pos, uint64_t y) {
    const nn__dispatcher* nn = s->nn;
    const uint64_t H = s->hidden, heads = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_HEADS), RD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(ROPE);
    const uint64_t PD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_PLAIN), VD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_VALUE);
    const uint64_t SL = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_LATENT), QR = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(QUERY_RANK);
    const uint64_t n = pos + 1u, QW = heads * (PD + RD), ON = heads * VD;
    const uint64_t cache = s->state[AI_BAIDU__ERNIE_5_5__STATE__CACHE], rope_keys = s->state[AI_BAIDU__ERNIE_5_5__STATE__ROPE_KEYS];
    const uint64_t scores = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SCORES), scores_rope = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SCORES_ROPE);
    const uint64_t turn = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(ANGLES_SPARSE) + 4u * pos * RD;
    const uint64_t expand = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(EXPAND);
    /* the indexer, where the table carries one: past the window and the selected positions it chooses what is attended */
    const uint64_t W = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(WINDOW), K = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SELECTED);
    const uint64_t IH = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_HEADS], ID = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_WIDTH];
    const uint64_t index_keys = s->state[AI_BAIDU__ERNIE_5_5__STATE__INDEX_KEYS];
    const bool indexed = IH != 0u, chosen = n > W + K;
    if (chosen && !indexed) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    if (indexed && (IH > 4096u || ID < RD || ID > 4096u
                    || !nn__primitives__fits(ID, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_NORM])
                    || !nn__primitives__fits(ID, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_NORM_BIAS])))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    if ((indexed && !nn__primitives__fits(n * ID, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__INDEX_KEYS]))
     || !nn__primitives__fits(n * SL, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__CACHE])
     || !nn__primitives__fits(n * RD, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__ROPE_KEYS])
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__ANGLES_SPARSE] < 4u * n * RD
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES] < 4u * heads * (n > heads ? n : heads)
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES_ROPE] < 4u * heads * n)
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    if (!nn__primitives__fits(QR, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__QUERY_NORM])
     || !nn__primitives__fits(SL, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE_NORM])
     || !nn__primitives__fits(heads, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__SINK])
     || s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__HEAD_MIX] < 4u * heads * heads
     || !nn__primitives__fits(heads * (PD + VD) * SL, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__EXPAND]))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t down = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QR + SL + RD), key_value = down + 2u * QR, key_rope = key_value + 2u * SL;
    const uint64_t rank = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QR), rank_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QR);
    const uint64_t up = ai_baidu__ernie_5_5__layer__zzprivate_take(s, QW + ON), query_rope = up + 2u * heads * PD, gate = up + 2u * QW;
    const uint64_t absorbed = ai_baidu__ernie_5_5__layer__zzprivate_take(s, heads * SL), attended = ai_baidu__ernie_5_5__layer__zzprivate_take(s, heads * SL);
    const uint64_t expanded = ai_baidu__ernie_5_5__layer__zzprivate_take(s, ON), mixed = ai_baidu__ernie_5_5__layer__zzprivate_take(s, ON);
    const uint64_t mixed_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, ON);
    /* the indexer's: the key before its norm; a choosing query's index heads and their weights, the positions it chooses
     * — a word each, their count after them — and those positions' rows of the cache and of the rotary keys */
    const uint64_t index_key = indexed ? ai_baidu__ernie_5_5__layer__zzprivate_take(s, ID) : 0u;
    const uint64_t index_query = chosen ? ai_baidu__ernie_5_5__layer__zzprivate_take(s, IH * ID) : 0u;
    const uint64_t index_weights = chosen ? ai_baidu__ernie_5_5__layer__zzprivate_take(s, IH) : 0u;
    const uint64_t selection = chosen ? ai_baidu__ernie_5_5__layer__zzprivate_take(s, 2u * (K + W + 2u)) : 0u;
    const uint64_t gathered = chosen ? ai_baidu__ernie_5_5__layer__zzprivate_take(s, (K + W) * SL) : 0u;
    const uint64_t gathered_rope = chosen ? ai_baidu__ernie_5_5__layer__zzprivate_take(s, (K + W) * RD) : 0u;
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;

    /* the query's rank, the position's latent and its rotary part from the input; the rank normed; the heads' plain parts,
     * then their rotary parts, then the output gate's logits from it */
    ai_baidu__ernie_5_5__layer__zzprivate_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__QUERY_DOWN, QR, AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE, SL + RD, hr, down, H);
    nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(rank), (uint16_t*)(uintptr_t)(down),
                   (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(QUERY_NORM)), QR, s->epsilon, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, rank_rotated, rank, QR);
    ai_baidu__ernie_5_5__layer__zzprivate_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__QUERY_UP, QW, AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT_GATE, ON, rank_rotated, up, QR);
    /* the position's row of the cache — its latent normed — and its rotary key turned */
    nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(cache + 2u * pos * SL), (uint16_t*)(uintptr_t)(key_value),
                   (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(KEY_VALUE_NORM)), SL, s->epsilon, s->over);
    nn->nn__vector__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(rope_keys + 2u * pos * RD), (uint16_t*)(uintptr_t)(key_rope),
                            (float*)(uintptr_t)(turn), 1u, RD, RD, 0u, s->over);
    nn->nn__vector__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(query_rope), (uint16_t*)(uintptr_t)(query_rope),
                            (float*)(uintptr_t)(turn), heads, RD, RD, 0u, s->over);
    /* a head's plain query absorbed into the latent through its key rows: its scores over the cache at 1/√(plain + rotary)
     * — the score's own 1/√latent times √(latent / (plain + rotary)) — plus the rotary scores, whose rows of QUERY_UP
     * carry the rest of that scale */
    nn->nn__vector__attention_absorb((uint16_t*)(uintptr_t)(absorbed), (uint16_t*)(uintptr_t)(up),
                           (uint16_t*)(uintptr_t)(expand), heads, PD, SL, PD + VD, sqrtf((float)SL / (float)(PD + RD)), s->over);
    /* ⭐ THE INDEXER. The position's index key — the input's map, its LayerNorm (the model's epsilon, 1e-6), its first RD
     * halves turned in two halves at `pos` — into its row of INDEX_KEYS; and past WINDOW + SELECTED positions the query's
     * index heads, turned the same way, and their weights score every position older than the window (in the rotary
     * scores' buffer, which is written after), the best SELECTED and the window's positions are the selection, and their
     * rows of the cache and of the rotary keys are gathered: what the heads attend. */
    uint64_t rows = cache, rows_rope = rope_keys, attend = n;
    if (indexed) {
        const uint64_t key_row = index_keys + 2u * pos * ID;
        ai_baidu__ernie_5_5__layer__zzprivate_times_at(s, AI_BAIDU__ERNIE_5_5__LAYER__INDEX_KEY,
                                                       s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_BITS], hr, index_key, ID, H);
        nn->nn__vector__layernorm((uint16_t*)(uintptr_t)(key_row), (const uint16_t*)(uintptr_t)(index_key),
                        (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(INDEX_NORM)),
                        (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(INDEX_NORM_BIAS)), ID, 1e-6f, s->over);
        nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)(key_row), (const uint16_t*)(uintptr_t)(key_row), (const float*)(uintptr_t)(turn),
                            1u, 1u, ID, ID, RD, s->over);
    }
    if (chosen) {
        const uint64_t older = n - W;
        ai_baidu__ernie_5_5__layer__zzprivate_times_at(s, AI_BAIDU__ERNIE_5_5__LAYER__INDEX_QUERY,
                                                       s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_BITS + 1u], rank_rotated, index_query,
                                                       IH * ID, QR);
        nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)(index_query), (const uint16_t*)(uintptr_t)(index_query),
                            (const float*)(uintptr_t)(turn), 1u, IH, ID, IH * ID, RD, s->over);
        ai_baidu__ernie_5_5__layer__zzprivate_times_at(s, AI_BAIDU__ERNIE_5_5__LAYER__INDEX_WEIGHTS,
                                                       s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_BITS + 2u], hr, index_weights, IH, H);
        nn->nn__vector__attention_index_scores((float*)(uintptr_t)(scores_rope), (const uint16_t*)(uintptr_t)(index_query),
                                     (const uint16_t*)(uintptr_t)(index_weights), (const uint16_t*)(uintptr_t)(index_keys), IH, ID, older, 1.0f);
        nn->nn__vector__attention_index_select((uint32_t*)(uintptr_t)(selection), (uint32_t*)(uintptr_t)(selection + 4u * (K + W)),
                                     (const float*)(uintptr_t)(scores_rope), older, K, 1u, older, W);
        nn->nn__vector__attention_index_gather((uint16_t*)(uintptr_t)(gathered), (const uint16_t*)(uintptr_t)(cache),
                                     (const uint32_t*)(uintptr_t)(selection), K + W, SL);
        nn->nn__vector__attention_index_gather((uint16_t*)(uintptr_t)(gathered_rope), (const uint16_t*)(uintptr_t)(rope_keys),
                                     (const uint32_t*)(uintptr_t)(selection), K + W, RD);
        rows = gathered; rows_rope = gathered_rope; attend = K + W;
    }
    nn->nn__vector__attention_score((float*)(uintptr_t)(scores), (uint16_t*)(uintptr_t)(absorbed),
                          (uint16_t*)(uintptr_t)(rows), heads, 1u, SL, attend);
    nn->nn__vector__attention_score((float*)(uintptr_t)(scores_rope), (uint16_t*)(uintptr_t)(query_rope),
                          (uint16_t*)(uintptr_t)(rows_rope), heads, 1u, RD, attend);
    nn->nn__vector__add_fp32_fp32_fp32((float*)(uintptr_t)(scores), (float*)(uintptr_t)(scores),
                             (float*)(uintptr_t)(scores_rope), heads * attend);
    nn->nn__vector__attention_softmax_sink((float*)(uintptr_t)(scores), (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(SINK)),
                                 heads, attend);
    /* a latent a head, through the head's value rows; the heads mixed; gated; the output's map */
    nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)(attended), (float*)(uintptr_t)(scores),
                        (uint16_t*)(uintptr_t)(rows), heads, 1u, SL, attend, s->over);
    nn->nn__vector__attention_expand((uint16_t*)(uintptr_t)(expanded), (uint16_t*)(uintptr_t)(attended),
                           (uint16_t*)(uintptr_t)(expand), heads, VD, SL, PD + VD, PD, s->over);
    nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)(mixed), (float*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(HEAD_MIX)),
                        (uint16_t*)(uintptr_t)(expanded), heads, 1u, VD, heads, s->over);
    nn->nn__vector__gate_sigmoid((uint16_t*)(uintptr_t)(mixed), (uint16_t*)(uintptr_t)(mixed),
                       (uint16_t*)(uintptr_t)(gate), ON, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, mixed_rotated, mixed, ON);
    ai_baidu__ernie_5_5__layer__zzprivate_times(s, AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT, mixed_rotated, y, H, ON);
    return 0u;
}

/* The attention site at `pos`: the streams collapsed and normed, the layer's attention, the streams mixed with its
 * answer. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_attention(ai_baidu__ernie_5_5__layer__site* s, uint64_t pos) {
    const uint64_t H = s->hidden, mix = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(ATTENTION_MIX);
    if (pos >= AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(CONTEXT)) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    if (!ai_baidu__ernie_5_5__layer__zzprivate_mix_fits(s, s->layer_room, AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_MIX_MAP,
                                                        s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_NORM]))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t collapsed = ai_baidu__ernie_5_5__layer__zzprivate_take(s, 2u * H), input = ai_baidu__ernie_5_5__layer__zzprivate_take(s, H);
    const uint64_t rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, H), y = ai_baidu__ernie_5_5__layer__zzprivate_take(s, H);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    ai_baidu__ernie_5_5__layer__zzprivate_collapse(s, s->layer, AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_MIX_MAP, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ATTENTION_NORM),
                                                   mix, collapsed, input);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, rotated, input, H);
    const uint64_t fault = s->sparse ? ai_baidu__ernie_5_5__layer__zzprivate_sparse(s, rotated, pos, y)
                                     : ai_baidu__ernie_5_5__layer__zzprivate_compressed(s, rotated, pos, y);
    if (fault != 0u) return fault;
    ai_baidu__ernie_5_5__layer__zzprivate_post(s, y, mix);
    return 0u;
}

/* The experts' site's input: the streams collapsed and normed into `*input`, rotated into `*rotated`, its mix kept in the
 * work's EXPERTS_MIX. The scratch starts over: the attention's parts are done with. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_experts_input(ai_baidu__ernie_5_5__layer__site* s, uint64_t* input, uint64_t* rotated) {
    const uint64_t H = s->hidden;
    if (!ai_baidu__ernie_5_5__layer__zzprivate_mix_fits(s, s->layer_room, AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_MIX_MAP,
                                                        s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_NORM]))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    s->next = s->work[AI_BAIDU__ERNIE_5_5__WORK__SCRATCH];
    const uint64_t collapsed = ai_baidu__ernie_5_5__layer__zzprivate_take(s, 2u * H);
    *input = ai_baidu__ernie_5_5__layer__zzprivate_take(s, H);
    *rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, H);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    ai_baidu__ernie_5_5__layer__zzprivate_collapse(s, s->layer, AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_MIX_MAP, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(EXPERTS_NORM),
                                                   AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(EXPERTS_MIX), collapsed, *input);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, *rotated, *input, H);
    return 0u;
}

/* The gated MLP on the rotated input `rotated` — the shared expert, a dense layer's MLP — its answer into `out`: the gate
 * and the up in one launch, the activation soft-capped, the down. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_gated(ai_baidu__ernie_5_5__layer__site* s, uint64_t rotated, uint64_t out) {
    const uint64_t H = s->hidden, I = s->inner;
    const uint64_t gate_up = ai_baidu__ernie_5_5__layer__zzprivate_take(s, 2u * I), activated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, I);
    const uint64_t activated_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, I);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    ai_baidu__ernie_5_5__layer__zzprivate_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__SHARED_GATE, I, AI_BAIDU__ERNIE_5_5__LAYER__SHARED_UP, I, rotated, gate_up, H);
    s->nn->nn__vector__softcap_silu_multiply((uint16_t*)(uintptr_t)(activated), (uint16_t*)(uintptr_t)(gate_up), 1u, I,
                                           s->work_r[AI_BAIDU__ERNIE_5_5__WORK__GATE_CAP], s->work_r[AI_BAIDU__ERNIE_5_5__WORK__UP_CAP], s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, activated_rotated, activated, I);
    ai_baidu__ernie_5_5__layer__zzprivate_times(s, AI_BAIDU__ERNIE_5_5__LAYER__SHARED_DOWN, activated_rotated, out, H, I);
    return 0u;
}

/* The layer at `pos` up to its experts, over the work's buffers: the attention site; then the experts' site up to its
 * experts — the two routers' logits on the input, the top `top_k` by the sum of their sigmoids plus the bias, weighed by
 * those sums over their total times each expert's factor; the handed input, the input through the latent's map, rotated, then
 * the weights; the shared expert's answer kept in the work's SHARED. The picks go into `picks`' cells, a node array's —
 * or, where `picks` is 0, into the handed input's own words past its weights, a chunk's row as nn's rows routine reads it. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_before(ai_baidu__ernie_5_5__layer__site* s, sys__engine__ctx* ctx, uint64_t pos, uint64_t picks) {
    const uint64_t H = s->hidden, E = s->experts, LW = s->latent;
    if (!nn__primitives__fits(2u * E * H, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__ROUTERS])
     || !nn__primitives__fits(E, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__ROUTER_BIAS])
     || !nn__primitives__fits(E, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__ROUTER_FACTOR]))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_attention(s, pos);
    if (fault != 0u) return fault;
    uint64_t input = 0u, rotated = 0u;
    fault = ai_baidu__ernie_5_5__layer__zzprivate_experts_input(s, &input, &rotated);
    if (fault != 0u) return fault;
    const uint64_t logits = ai_baidu__ernie_5_5__layer__zzprivate_take(s, 2u * E), latent = ai_baidu__ernie_5_5__layer__zzprivate_take(s, LW);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    const uint64_t hand = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(HAND);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_gated(s, rotated, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SHARED));
    if (fault != 0u) return fault;
    ai_baidu__ernie_5_5__layer__zzprivate_times(s, AI_BAIDU__ERNIE_5_5__LAYER__LATENT_IN, rotated, latent, LW, H);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, hand, latent, LW);
    s->nn->nn__expert__multiply_fp16((uint16_t*)(uintptr_t)(logits), (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ROUTERS)),
                                   (uint16_t*)(uintptr_t)(input), 2u * E, H, s->over);
    if (picks != 0u)
        return nn__routed__top_k_scored_pair(ctx, s->nn, picks, hand + 2u * LW, logits, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ROUTER_BIAS),
                                             AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ROUTER_FACTOR), E, s->top_k, NN__VECTOR__SCORE_SIGMOID, 0);
    s->nn->nn__vector__top_k_scored_pair((uint64_t*)(uintptr_t)(hand + AI_BAIDU__ERNIE_5_5__HAND__PICKS(LW)), 1u, (uint16_t*)(uintptr_t)(hand + 2u * LW),
                                       (const uint16_t*)(uintptr_t)(logits), (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ROUTER_BIAS)),
                                       (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ROUTER_FACTOR)), E, s->top_k, NN__VECTOR__SCORE_SIGMOID);
    return 0u;
}

/* The layer after its experts, over the work's buffers: the experts' sum `routed` normed, through the latent's map back
 * to the model's width, plus the shared expert's answer; the streams mixed with it by the mix the site kept. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_after(ai_baidu__ernie_5_5__layer__site* s, uint64_t routed) {
    const uint64_t H = s->hidden, LW = s->latent;
    if (!nn__primitives__fits(LW, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__LATENT_NORM])) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t normed = ai_baidu__ernie_5_5__layer__zzprivate_take(s, LW), normed_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, LW);
    const uint64_t y = ai_baidu__ernie_5_5__layer__zzprivate_take(s, H);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    s->nn->nn__vector__rmsnorm_hadamard_rotate((uint16_t*)(uintptr_t)(normed_rotated), (uint16_t*)(uintptr_t)(normed),
                             (uint16_t*)(uintptr_t)(routed), (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(LATENT_NORM)),
                             (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SIGNS)), LW, s->epsilon, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_times(s, AI_BAIDU__ERNIE_5_5__LAYER__LATENT_OUT, normed_rotated, y, H, LW);
    s->nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)(y), (uint16_t*)(uintptr_t)(y),
                                (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SHARED)), H, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_post(s, y, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(EXPERTS_MIX));
    return 0u;
}

/* A layer whose MLP is dense at `pos`, over the work's buffers: the attention site, then the MLP on the experts' site's
 * input, the streams mixed with its answer. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_dense(ai_baidu__ernie_5_5__layer__site* s, uint64_t pos) {
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_attention(s, pos);
    if (fault != 0u) return fault;
    uint64_t input = 0u, rotated = 0u;
    fault = ai_baidu__ernie_5_5__layer__zzprivate_experts_input(s, &input, &rotated);
    if (fault != 0u) return fault;
    const uint64_t y = ai_baidu__ernie_5_5__layer__zzprivate_take(s, s->hidden);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_gated(s, rotated, y);
    if (fault != 0u) return fault;
    ai_baidu__ernie_5_5__layer__zzprivate_post(s, y, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(EXPERTS_MIX));
    return 0u;
}

/* ⭐ A CHUNK OF A PROMPT: `n` positions through one layer in one verb. A chunk's work table is the work's with a row a
 * position where a position's own are — the streams, the experts' mix, the handed input (a HAND__ROW, its picks in it) and the
 * shared expert's answer — and the scratch the chunk's rows of every step. */
typedef struct ai_baidu__ernie_5_5__layer__chunk {
    uint64_t streams, experts_mix, hand, shared;            /* the chunk's first rows */
} ai_baidu__ernie_5_5__layer__chunk;

/* The chunk the work's table holds `n` rows of into `c`; false where it holds fewer, or `n` is none or too many. */
static bool ai_baidu__ernie_5_5__layer__zzprivate_chunk(const ai_baidu__ernie_5_5__layer__site* s, uint64_t n, ai_baidu__ernie_5_5__layer__chunk* c) {
    if (n == 0u || n > AI_BAIDU__ERNIE_5_5__SLICE_ROWS_MAX
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__STREAMS] / (4ull * s->streams * s->hidden) < n
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__EXPERTS_MIX] / AI_BAIDU__ERNIE_5_5__MIX_BYTES < n
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__HAND] / AI_BAIDU__ERNIE_5_5__HAND__ROW(s->latent, s->top_k) < n
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SHARED] / (2ull * s->hidden) < n)
        return false;
    c->streams = s->work[AI_BAIDU__ERNIE_5_5__WORK__STREAMS]; c->experts_mix = s->work[AI_BAIDU__ERNIE_5_5__WORK__EXPERTS_MIX];
    c->hand = s->work[AI_BAIDU__ERNIE_5_5__WORK__HAND]; c->shared = s->work[AI_BAIDU__ERNIE_5_5__WORK__SHARED];
    return true;
}

/* ⭐ THE CHUNK's ROWS AT ONCE. A site's collapse, its norms and turns, every map — a matrix times the chunk's rows in one
 * launch, nn's rows product over pairs of a row in and a row out — the activation and the streams' mix run over all `n`
 * rows; what reads the caches runs a row, or a block of rows, at a time in position order, a row attending what the rows
 * before it left there. ⛳ A ROWS PRODUCT SUMS IN ITS OWN ORDER: a chunk's answer is a position at a time's within the
 * bound the model's test holds a prompt read as rows to, not to the bit. The parts are taken from the scratch on 256-byte
 * boundaries, where the families' rows kernels fit. */
static inline uint64_t ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(ai_baidu__ernie_5_5__layer__site* s, uint64_t bytes) {
    const uint64_t at = (s->next + 255ull) & ~255ull;
    if (at > s->end || s->end - at < bytes) {
        s->short_of_scratch = true;
        return s->work[AI_BAIDU__ERNIE_5_5__WORK__SCRATCH];
    }
    s->next = at + bytes;
    return at;
}

/* `n` pairs of row `t` in and row `t` out at `pairs`. */
static inline void ai_baidu__ernie_5_5__layer__zzprivate_pairs(const ai_baidu__ernie_5_5__layer__site* s, uint64_t pairs, uint64_t n) {
    s->nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)(pairs), n, 1u, 0u, 1u, 0u);
}

/* The matrix at cells `cell` and `cell + 1` of the layer's table, `bits` wide, times each of the `n` rows of `x` (`cols`
 * halves, rotated) the pairs name: `rows` answers a row into `out`. */
static void ai_baidu__ernie_5_5__layer__zzprivate_rows_times_at(const ai_baidu__ernie_5_5__layer__site* s, unsigned cell, uint64_t bits, uint64_t x, uint64_t out, uint64_t pairs,
                                                                uint64_t n, uint64_t rows, uint64_t cols) {
    s->nn->nn__expert__rows((uint16_t*)(uintptr_t)(out), (const uint8_t*)(uintptr_t)s->layer[cell], s->layer_room[cell],
                            (const uint8_t*)(uintptr_t)s->layer[cell + 1u], s->layer_room[cell + 1u], (const uint16_t*)(uintptr_t)(x),
                            (const uint32_t*)(uintptr_t)(pairs), n, bits, rows, cols, s->over);
}

/* Matrix `m` of the layer's table over the chunk's rows. */
static void ai_baidu__ernie_5_5__layer__zzprivate_rows_times(const ai_baidu__ernie_5_5__layer__site* s, unsigned m, uint64_t x, uint64_t out, uint64_t pairs, uint64_t n, uint64_t rows,
                                                             uint64_t cols) {
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times_at(s, 2u * m, s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__BITS + m], x, out, pairs, n, rows, cols);
}

/* Matrices `first` and `second` over the chunk's rows in one launch: every row's `rows_first` answers of `first`, then
 * every row's `rows_second` of `second`. */
static void ai_baidu__ernie_5_5__layer__zzprivate_rows_times_two(const ai_baidu__ernie_5_5__layer__site* s, unsigned first, uint64_t rows_first, unsigned second, uint64_t rows_second,
                                                                 uint64_t x, uint64_t out, uint64_t pairs, uint64_t n, uint64_t cols) {
    nn__expert_groups g = {};
    g.codes[0] = s->layer[2u * first]; g.luts[0] = s->layer[2u * first + 1u]; g.out_rows[0] = rows_first;
    g.d[0] = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__BITS + first]; g.out_at[0] = 0u; g.pairs_at[0] = 0u; g.pairs[0] = n;
    g.codes[1] = s->layer[2u * second]; g.luts[1] = s->layer[2u * second + 1u]; g.out_rows[1] = rows_second;
    g.d[1] = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__BITS + second]; g.out_at[1] = n * rows_first; g.pairs_at[1] = 0u; g.pairs[1] = n;
    g.count = 2u;
    s->nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(out), g, (const uint16_t*)(uintptr_t)(x),
                                                                   (const uint32_t*)(uintptr_t)(pairs), cols, s->over);
}

/* `rows` rows of `cols` halves turned as the pack's matrices are: a row a power of two wide up to 512 one block, a row
 * of 512s blocks of 512, any other the ladder's blocks. */
static void ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(const ai_baidu__ernie_5_5__layer__site* s, uint64_t out, uint64_t in, uint64_t rows, uint64_t cols) {
    const uint64_t signs = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SIGNS);
    const bool power_of_two = (cols & (cols - 1u)) == 0u;
    if ((power_of_two && cols <= 512u) || cols % 512u == 0u)
        s->nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)(out), (const uint16_t*)(uintptr_t)(in), (const uint16_t*)(uintptr_t)(signs),
                                         rows * cols, power_of_two && cols <= 512u ? cols : 512u, 0u, s->over);
    else
        s->nn->nn__matrix__hadamard_ladder((uint16_t*)(uintptr_t)(out), (const uint16_t*)(uintptr_t)(in), (const uint16_t*)(uintptr_t)(signs),
                                         cols, rows, s->over);
}

/* A site's input over the chunk: each row's mix into its record of `mix` (MIX_BYTES a row), its streams collapsed into
 * its row of `collapsed` (floats) and normed into its row of `out` (halves). */
static void ai_baidu__ernie_5_5__layer__zzprivate_collapse_rows(const ai_baidu__ernie_5_5__layer__site* s, const uint64_t* cells, unsigned map, uint64_t norm, uint64_t mix,
                                                                uint64_t collapsed, uint64_t out, uint64_t n) {
    const uint64_t H = s->hidden, M = s->streams, streams = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(STREAMS), record = AI_BAIDU__ERNIE_5_5__MIX_BYTES / 4u;
    s->nn->nn__matrix__attention_hyper_connection_logits_fp32((float*)(uintptr_t)(mix) + NN__HYPER__MIX(M), (const float*)(uintptr_t)(streams),
                             (const uint16_t*)(uintptr_t)(cells[map]), H, M, s->epsilon, n, record);
    s->nn->nn__matrix__attention_hyper_connection_pre_fp32((float*)(uintptr_t)(collapsed), (float*)(uintptr_t)(mix),
                          (const float*)(uintptr_t)(streams), (const uint16_t*)(uintptr_t)(cells[map + 1u]),
                          (const uint16_t*)(uintptr_t)(cells[map + 2u]), H, M, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(MIX_ITERATIONS),
                          s->work_r[AI_BAIDU__ERNIE_5_5__WORK__MIX_EPSILON], n, record);
    s->nn->nn__matrix__rmsnorm_fp32_fp16_fp16((uint16_t*)(uintptr_t)(out), (const float*)(uintptr_t)(collapsed),
                        (const uint16_t*)(uintptr_t)(norm), H, n, 1u, s->epsilon, s->over);
}

/* Every row's streams mixed with its row of a site's answer `y` by its record of `mix`. */
static void ai_baidu__ernie_5_5__layer__zzprivate_post_rows(const ai_baidu__ernie_5_5__layer__site* s, uint64_t y, uint64_t mix, uint64_t n) {
    const uint64_t streams = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(STREAMS), M = s->streams, record = AI_BAIDU__ERNIE_5_5__MIX_BYTES / 4u;
    s->nn->nn__matrix__attention_hyper_connection_post_fp32((float*)(uintptr_t)(streams), (const float*)(uintptr_t)(streams),
                           (const uint16_t*)(uintptr_t)(y), (const float*)(uintptr_t)(mix) + M, record,
                           (const float*)(uintptr_t)(mix) + 2u * M, record, s->hidden, M, n);
}

/* ⭐ COMPRESSED ATTENTION over positions `first … first + n − 1`, from the site's inputs rotated `hr` into `y`. Each row
 * attends the ring as a position at a time leaves it once its own latent is written — a ring's place holding the
 * position a window before until the row that replaces it — and the latents pooled from the groups complete by then. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_compressed_rows(ai_baidu__ernie_5_5__layer__site* s, uint64_t hr, uint64_t first, uint64_t n, uint64_t pairs, uint64_t y) {
    const nn__dispatcher* nn = s->nn;
    const uint64_t H = s->hidden, heads = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEADS), HD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(HEAD_WIDTH);
    const uint64_t RD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(ROPE), QR = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(QUERY_RANK);
    const uint64_t OR = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(OUTPUT_RANK), G = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(GROUPS);
    const uint64_t WN = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(WINDOW), R = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(RATIO);
    const uint64_t QW = heads * HD, GW = QW / G, ON = G * OR, past = first + n;
    const uint64_t most = (past < WN ? past : WN) + past / R;
    const uint64_t cache = s->state[AI_BAIDU__ERNIE_5_5__STATE__CACHE], group = s->state[AI_BAIDU__ERNIE_5_5__STATE__GROUP];
    const uint64_t scores = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SCORES), tail = 2u * (HD - RD);
    const uint64_t angles = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(ANGLES), turn = angles + 4u * first * RD;
    const unsigned groups_matrix = AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT_GROUPS;
    if (!nn__primitives__fits((WN + past / R) * HD, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__CACHE])
     || !nn__primitives__fits(2u * R * HD, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__GROUP])
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__ANGLES] < 4u * past * RD
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES] < 4u * heads * (most > heads ? most : heads))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    if (!nn__primitives__fits(QR, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__QUERY_NORM])
     || !nn__primitives__fits(HD, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE_NORM])
     || !nn__primitives__fits(heads, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__SINK])
     || s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__HEAD_MIX] < 4u * heads * heads
     || !nn__primitives__fits(HD, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_NORM])
     || !nn__primitives__fits(R * HD, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_PLACES])
     || s->layer_room[2u * groups_matrix] % ON != 0u || s->layer_room[2u * groups_matrix + 1u] < 2u * ON)
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t down = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * (QR + HD)), key_value = down + 2u * n * QR;
    const uint64_t rank = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * QR), rank_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * QR);
    const uint64_t up = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * (QW + ON)), gate = up + 2u * n * QW;
    const uint64_t query = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * QW), mixed = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * QW);
    const uint64_t mixed_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * QW);
    const uint64_t grouped = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * ON), grouped_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * ON);
    const uint64_t pooled_from = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 4u * n * HD), pooled_gates = pooled_from + 2u * n * HD;
    const uint64_t pooled = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * HD);
    const uint64_t group_pairs = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 8u * n * G);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;

    /* every row's rank and latent; the ranks normed and turned; every row's queries and output gate's logits; each head
     * of each row normed by its own size, its tail turned by its row's angles; the latents normed, their tails turned;
     * the compressor's latents, then its gates */
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__QUERY_DOWN, QR, AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE, HD, hr, down, pairs, n, H);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(rank), (const uint16_t*)(uintptr_t)(down),
                   (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(QUERY_NORM)), QR, n, QR, QR, s->epsilon, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, rank_rotated, rank, n, QR);
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__QUERY_UP, QW, AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT_GATE, ON, rank_rotated, up, pairs, n, QR);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(query), (const uint16_t*)(uintptr_t)(up),
                   (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(ONES)), HD, n * heads, HD, HD, s->epsilon, s->over);
    nn->nn__matrix__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(query + tail), (const uint16_t*)(uintptr_t)(query + tail),
                            (const float*)(uintptr_t)(turn), n, heads, HD, QW, RD, 0u, s->over);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(key_value), (const uint16_t*)(uintptr_t)(key_value),
                   (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(KEY_VALUE_NORM)), HD, n, HD, HD, s->epsilon, s->over);
    nn->nn__matrix__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(key_value + tail), (const uint16_t*)(uintptr_t)(key_value + tail),
                            (const float*)(uintptr_t)(turn), n, 1u, HD, HD, RD, 0u, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_KEY_VALUE, HD, AI_BAIDU__ERNIE_5_5__LAYER__COMPRESSOR_GATE, HD, hr, pooled_from, pairs, n, H);
    /* the chunk's groups first: each row's compressor latent and gate into the group being filled, a run of rows at once
     * up to its last, and a group pooled where it completes — normed, its tail turned at the group's first position,
     * written after the ring; none of it reads the ring */
    for (uint64_t t = 0u; t < n; ++t) {
        const uint64_t pos = first + t, slot = pos % R;
        if (t == 0u || slot == 0u) {
            const uint64_t run = R - slot < n - t ? R - slot : n - t;
            nn->nn__matrix__copy((uint16_t*)(uintptr_t)(group + 2u * slot * HD), HD, (const uint16_t*)(uintptr_t)(pooled_from + 2u * t * HD), HD, HD, run);
            nn->nn__matrix__copy((uint16_t*)(uintptr_t)(group + 2u * (R + slot) * HD), HD, (const uint16_t*)(uintptr_t)(pooled_gates + 2u * t * HD), HD, HD, run);
        }
        if (slot + 1u == R) {
            const uint64_t latent = cache + 2u * (WN + pos / R) * HD;
            nn->nn__vector__attention_index_pool((uint16_t*)(uintptr_t)(pooled), (uint16_t*)(uintptr_t)(group),
                              (uint16_t*)(uintptr_t)(group + 2u * R * HD),
                              (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(COMPRESSOR_PLACES)), 0u, 1u, HD, R, s->over);
            nn->nn__vector__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(latent), (uint16_t*)(uintptr_t)(pooled),
                           (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(COMPRESSOR_NORM)), HD, s->epsilon, s->over);
            nn->nn__vector__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(latent + tail), (uint16_t*)(uintptr_t)(latent + tail),
                                    (float*)(uintptr_t)(angles + 4u * (pos + 1u - R) * RD), 1u, HD, RD, 0u, s->over);
        }
    }
    /* every row's heads over the ring as its own row left it and the pooled latents, with their sink, into its row of
     * `mixed_rotated`, free until the output's rotation. In blocks of rows, as many as the rotary scores' room holds the
     * keys of and the scores' room the scores of: each row's keys gathered in the ring's place order
     * (`nn__matrix__attention_ring_gather`), its scores over them a row at a time — the one-row door, whose kernel its
     * length chooses — then the block's softmaxes and mixes at once, each the one-row door's bits; the ring written after,
     * the chunk's last `WN` rows into their places. Where not one row's fit, a row at a time over the ring itself, its
     * latent written as its row is reached. Then every row's heads mixed at once by the head mix — its lengths all
     * `heads`, written where the groups' pairs go after. */
    const uint64_t keys = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SCORES_ROPE), keys_row = most * HD, scores_row = heads * most;
    const uint64_t lens = group_pairs;
    uint64_t block = n;
    if (s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES_ROPE] / (2u * keys_row) < block) block = s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES_ROPE] / (2u * keys_row);
    if (s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES] / (4u * scores_row) < block) block = s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES] / (4u * scores_row);
    if (block == 0u) {
        for (uint64_t t = 0u; t < n; ++t) {
            const uint64_t pos = first + t, attend = (pos + 1u < WN ? pos + 1u : WN) + (pos + 1u) / R;
            nn->nn__vector__copy((uint16_t*)(uintptr_t)(cache + 2u * (pos % WN) * HD), (const uint16_t*)(uintptr_t)(key_value + 2u * t * HD), HD);
            nn->nn__vector__attention_score((float*)(uintptr_t)(scores), (uint16_t*)(uintptr_t)(query + 2u * t * QW),
                                  (uint16_t*)(uintptr_t)(cache), heads, 1u, HD, attend);
            nn->nn__vector__attention_softmax_sink((float*)(uintptr_t)(scores), (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(SINK)), heads, attend);
            nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)(mixed_rotated + 2u * t * QW), (float*)(uintptr_t)(scores),
                                (uint16_t*)(uintptr_t)(cache), heads, 1u, HD, attend, s->over);
        }
    } else {
        for (uint64_t u0 = 0u; u0 < n; u0 += block) {
            const uint64_t b = block < n - u0 ? block : n - u0;
            nn->nn__matrix__attention_ring_gather((uint16_t*)(uintptr_t)(keys), keys_row, (uint32_t*)(uintptr_t)(lens), (const uint16_t*)(uintptr_t)(cache),
                                    (const uint16_t*)(uintptr_t)(key_value), (const uint16_t*)(uintptr_t)(cache + 2u * WN * HD), WN, R, HD, first,
                                    first + u0, most, b);
            for (uint64_t t = u0; t < u0 + b; ++t) {
                const uint64_t pos = first + t, attend = (pos + 1u < WN ? pos + 1u : WN) + (pos + 1u) / R;
                nn->nn__vector__attention_score((float*)(uintptr_t)(scores + 4u * (t - u0) * scores_row), (uint16_t*)(uintptr_t)(query + 2u * t * QW),
                                      (uint16_t*)(uintptr_t)(keys + 2u * (t - u0) * keys_row), heads, 1u, HD, attend);
            }
            nn->nn__matrix__attention_softmax_sink((float*)(uintptr_t)(scores), scores_row, (const uint32_t*)(uintptr_t)(lens),
                                     (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(SINK)), heads, b);
            nn->nn__matrix__attention_mix((uint16_t*)(uintptr_t)(mixed_rotated + 2u * u0 * QW), QW, (const float*)(uintptr_t)(scores), scores_row,
                                (const uint16_t*)(uintptr_t)(keys), keys_row, (const uint32_t*)(uintptr_t)(lens), heads, 1u, HD, b, s->over);
        }
        for (uint64_t t = n > WN ? n - WN : 0u; t < n;) {
            const uint64_t place = (first + t) % WN, run = WN - place < n - t ? WN - place : n - t;
            nn->nn__matrix__copy((uint16_t*)(uintptr_t)(cache + 2u * place * HD), HD, (const uint16_t*)(uintptr_t)(key_value + 2u * t * HD), HD, HD, run);
            t += run;
        }
    }
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)(group_pairs), n, 0u, heads, 0u, heads);
    nn->nn__matrix__attention_mix((uint16_t*)(uintptr_t)(mixed), QW, (const float*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(HEAD_MIX)), 0u,
                        (const uint16_t*)(uintptr_t)(mixed_rotated), QW, (const uint32_t*)(uintptr_t)(group_pairs), heads, 1u, HD, n, s->over);
    nn->nn__matrix__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(mixed + tail), (const uint16_t*)(uintptr_t)(mixed + tail),
                            (const float*)(uintptr_t)(turn), n, heads, HD, QW, RD, 1u, s->over);
    /* the output, low-rank in groups: a row's groups are rows of their own, group `j`'s through its own `OR` rows of the
     * one record; the groups' answers gated, then through the output's second map */
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, mixed_rotated, mixed, n * G, GW);
    const uint64_t codes = s->layer[2u * groups_matrix], scales = s->layer[2u * groups_matrix + 1u];
    const uint64_t row_bytes = s->layer_room[2u * groups_matrix] / ON;
    for (uint64_t j = 0u; j < G; ++j)
        nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)(group_pairs + 8u * j * n), n, G, j, G, j);
    for (uint64_t j0 = 0u; j0 < G; j0 += NN__EXPERT_GROUPS__MAX) {
        nn__expert_groups o = {};
        for (uint64_t j = j0; j < G && j - j0 < NN__EXPERT_GROUPS__MAX; ++j, ++o.count) {
            const unsigned i = (unsigned)(j - j0);
            o.codes[i] = codes + j * OR * row_bytes; o.luts[i] = scales + 2u * j * OR; o.out_rows[i] = OR;
            o.d[i] = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__BITS + groups_matrix]; o.out_at[i] = 0u; o.pairs_at[i] = j * n; o.pairs[i] = n;
        }
        nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(grouped), o, (const uint16_t*)(uintptr_t)(mixed_rotated),
                                                                   (const uint32_t*)(uintptr_t)(group_pairs), GW, s->over);
    }
    nn->nn__vector__gate_sigmoid((uint16_t*)(uintptr_t)(grouped), (uint16_t*)(uintptr_t)(grouped), (uint16_t*)(uintptr_t)(gate), n * ON, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, grouped_rotated, grouped, n, ON);
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times(s, AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT, grouped_rotated, y, pairs, n, H, ON);
    return 0u;
}

/* ⭐ SPARSE ATTENTION over positions `first … first + n − 1`, from the site's inputs rotated `hr` into `y`. The chunk's
 * rows of the cache, of the rotary keys and of the indexer's keys are written first: a row attends the positions to its
 * own, and its indexer scores those older than its window. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_sparse_rows(ai_baidu__ernie_5_5__layer__site* s, uint64_t hr, uint64_t first, uint64_t n, uint64_t pairs, uint64_t y) {
    const nn__dispatcher* nn = s->nn;
    const uint64_t H = s->hidden, heads = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_HEADS), RD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(ROPE);
    const uint64_t PD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_PLAIN), VD = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_VALUE);
    const uint64_t SL = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SPARSE_LATENT), QR = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(QUERY_RANK);
    const uint64_t past = first + n, QW = heads * (PD + RD), ON = heads * VD;
    const uint64_t cache = s->state[AI_BAIDU__ERNIE_5_5__STATE__CACHE], rope_keys = s->state[AI_BAIDU__ERNIE_5_5__STATE__ROPE_KEYS];
    const uint64_t scores = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SCORES), scores_rope = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SCORES_ROPE);
    const uint64_t turn = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(ANGLES_SPARSE) + 4u * first * RD;
    const uint64_t expand = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(EXPAND);
    const uint64_t WN = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(WINDOW), K = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(SELECTED);
    const uint64_t IH = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_HEADS], ID = s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_WIDTH];
    const uint64_t index_keys = s->state[AI_BAIDU__ERNIE_5_5__STATE__INDEX_KEYS];
    const bool indexed = IH != 0u, chosen = past > WN + K;
    if (chosen && !indexed) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    if (indexed && (IH > 4096u || ID < RD || ID > 4096u
                    || !nn__primitives__fits(ID, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_NORM])
                    || !nn__primitives__fits(ID, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_NORM_BIAS])))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    if ((indexed && !nn__primitives__fits(past * ID, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__INDEX_KEYS]))
     || !nn__primitives__fits(past * SL, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__CACHE])
     || !nn__primitives__fits(past * RD, s->state_room[AI_BAIDU__ERNIE_5_5__STATE__ROPE_KEYS])
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__ANGLES_SPARSE] < 4u * past * RD
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES] < 4u * heads * (past > heads ? past : heads)
     || s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES_ROPE] < 4u * heads * past)
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    if (!nn__primitives__fits(QR, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__QUERY_NORM])
     || !nn__primitives__fits(SL, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE_NORM])
     || !nn__primitives__fits(heads, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__SINK])
     || s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__HEAD_MIX] < 4u * heads * heads
     || !nn__primitives__fits(heads * (PD + VD) * SL, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__EXPAND]))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t KW = SL + RD;
    const uint64_t down = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * (QR + KW)), key_value = down + 2u * n * QR;
    const uint64_t rank = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * QR), rank_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * QR);
    const uint64_t up = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * (QW + ON)), gate = up + 2u * n * QW;
    const uint64_t plain = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * heads * PD);
    const uint64_t absorbed = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * heads * SL), attended = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * heads * SL);
    const uint64_t expanded = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * ON), mixed = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * ON);
    const uint64_t mixed_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * ON);
    /* the indexer's: the chunk's keys before their norm; where a row chooses, every row's index heads and their weights */
    const uint64_t index_key = indexed ? ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * ID) : 0u;
    const uint64_t index_query = chosen ? ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * IH * ID) : 0u;
    const uint64_t index_weights = chosen ? ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * IH) : 0u;
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    /* ⭐ THE ROWS THAT CHOOSE, A BLOCK AT A TIME. A row up to WINDOW + SELECTED positions attends every position to its own;
     * the rest — the chunk's last rows, as a row's positions only grow — choose theirs, `block` rows at once: for each its
     * choice (SELECTED positions and its window, a word each) and its count, and those positions' rows of the cache and of
     * the rotary keys. The block is as many rows as the scratch left and the two scores' buffers hold —
     * each row's index scores over the positions older than its window, then its heads' scores over what it chose — and
     * one row at least. */
    const uint64_t attended_most = K + WN, plain_rows = (WN + K > first ? WN + K - first : 0u);
    const uint64_t dense = plain_rows < n ? plain_rows : n;
    uint64_t block = 0u, selection = 0u, counts = 0u, gathered = 0u, gathered_rope = 0u;
    if (chosen) {
        const uint64_t row_bytes = 4u * attended_most + 4u + 2u * attended_most * (SL + RD), parts_slack = 4u * 256u;
        const uint64_t left = s->end - s->next > parts_slack ? s->end - s->next - parts_slack : 0u;
        const uint64_t heads_bytes = 4u * heads * attended_most, index_bytes = 4u * (past - WN);
        const uint64_t rope_bytes = heads_bytes > index_bytes ? heads_bytes : index_bytes;
        block = n - dense;
        if (left / row_bytes < block) block = left / row_bytes;
        if (s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES] / heads_bytes < block) block = s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES] / heads_bytes;
        if (s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES_ROPE] / rope_bytes < block) block = s->work_room[AI_BAIDU__ERNIE_5_5__WORK__SCORES_ROPE] / rope_bytes;
        if (block == 0u) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
        selection = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 4u * block * attended_most);
        counts = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 4u * block);
        gathered = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * block * attended_most * SL);
        gathered_rope = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * block * attended_most * RD);
        if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    }

    /* every row's rank, its latent and its rotary part; the ranks normed and turned; every row's heads' plain parts, their
     * rotary parts and its output gate's logits */
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__QUERY_DOWN, QR, AI_BAIDU__ERNIE_5_5__LAYER__KEY_VALUE, KW, hr, down, pairs, n, H);
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(rank), (const uint16_t*)(uintptr_t)(down),
                   (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(QUERY_NORM)), QR, n, QR, QR, s->epsilon, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, rank_rotated, rank, n, QR);
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__QUERY_UP, QW, AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT_GATE, ON, rank_rotated, up, pairs, n, QR);
    /* the chunk's rows of the cache — each latent normed — and of the rotary keys, turned; the queries' rotary parts
     * turned; every row's plain queries together, absorbed into the latent */
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(cache + 2u * first * SL), (const uint16_t*)(uintptr_t)(key_value),
                   (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(KEY_VALUE_NORM)), SL, n, KW, SL, s->epsilon, s->over);
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)(rope_keys + 2u * first * RD), RD, (const uint16_t*)(uintptr_t)(key_value + 2u * SL), KW, RD, n);
    nn->nn__matrix__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(rope_keys + 2u * first * RD), (const uint16_t*)(uintptr_t)(rope_keys + 2u * first * RD),
                            (const float*)(uintptr_t)(turn), n, 1u, RD, RD, RD, 0u, s->over);
    nn->nn__matrix__rotate_adjacent_pairs((uint16_t*)(uintptr_t)(up + 2u * heads * PD), (const uint16_t*)(uintptr_t)(up + 2u * heads * PD),
                            (const float*)(uintptr_t)(turn), n, heads, RD, QW, RD, 0u, s->over);
    nn->nn__matrix__copy((uint16_t*)(uintptr_t)(plain), heads * PD, (const uint16_t*)(uintptr_t)(up), QW, heads * PD, n);
    nn->nn__matrix__attention_absorb((uint16_t*)(uintptr_t)(absorbed), (const uint16_t*)(uintptr_t)(plain),
                           (const uint16_t*)(uintptr_t)(expand), heads, PD, SL, PD + VD, sqrtf((float)SL / (float)(PD + RD)), n, s->over);
    /* ⭐ THE INDEXER. The chunk's index keys — the inputs' map, each row's LayerNorm (the model's epsilon, 1e-6), its
     * first RD halves turned in two halves at its position — into their rows of INDEX_KEYS; and where a row of the chunk
     * is past WINDOW + SELECTED positions, every row's index heads, turned the same way, and their weights. */
    if (indexed) {
        ai_baidu__ernie_5_5__layer__zzprivate_rows_times_at(s, AI_BAIDU__ERNIE_5_5__LAYER__INDEX_KEY, s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_BITS], hr, index_key, pairs, n, ID, H);
        for (uint64_t t = 0u; t < n; ++t)
            nn->nn__vector__layernorm((uint16_t*)(uintptr_t)(index_keys + 2u * (first + t) * ID), (const uint16_t*)(uintptr_t)(index_key + 2u * t * ID),
                            (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(INDEX_NORM)), (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(INDEX_NORM_BIAS)), ID, 1e-6f, s->over);
        nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)(index_keys + 2u * first * ID), (const uint16_t*)(uintptr_t)(index_keys + 2u * first * ID),
                            (const float*)(uintptr_t)(turn), n, 1u, ID, ID, RD, s->over);
    }
    if (chosen) {
        ai_baidu__ernie_5_5__layer__zzprivate_rows_times_at(s, AI_BAIDU__ERNIE_5_5__LAYER__INDEX_QUERY, s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_BITS + 1u], rank_rotated, index_query, pairs, n, IH * ID, QR);
        nn->nn__matrix__rotate_halves((uint16_t*)(uintptr_t)(index_query), (const uint16_t*)(uintptr_t)(index_query),
                            (const float*)(uintptr_t)(turn), n, IH, ID, IH * ID, RD, s->over);
        ai_baidu__ernie_5_5__layer__zzprivate_rows_times_at(s, AI_BAIDU__ERNIE_5_5__LAYER__INDEX_WEIGHTS, s->layer_v[AI_BAIDU__ERNIE_5_5__LAYER__INDEX_BITS + 2u], hr, index_weights, pairs, n, IH, H);
    }
    /* a row up to WINDOW + SELECTED positions at a time: its heads over every position to its own — the latent's scores at
     * 1/√(plain + rotary) plus the rotary ones — with their sink, and a latent a head */
    for (uint64_t t = 0u; t < dense; ++t) {
        const uint64_t attend = first + t + 1u;
        nn->nn__vector__attention_score((float*)(uintptr_t)(scores), (uint16_t*)(uintptr_t)(absorbed + 2u * t * heads * SL),
                              (uint16_t*)(uintptr_t)(cache), heads, 1u, SL, attend);
        nn->nn__vector__attention_score((float*)(uintptr_t)(scores_rope), (uint16_t*)(uintptr_t)(up + 2u * (t * QW + heads * PD)),
                              (uint16_t*)(uintptr_t)(rope_keys), heads, 1u, RD, attend);
        nn->nn__vector__add_fp32_fp32_fp32((float*)(uintptr_t)(scores), (float*)(uintptr_t)(scores), (float*)(uintptr_t)(scores_rope), heads * attend);
        nn->nn__vector__attention_softmax_sink((float*)(uintptr_t)(scores), (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(SINK)), heads, attend);
        nn->nn__vector__attention_mix((uint16_t*)(uintptr_t)(attended + 2u * t * heads * SL), (float*)(uintptr_t)(scores),
                            (uint16_t*)(uintptr_t)(cache), heads, 1u, SL, attend, s->over);
    }
    /* a block of the rows past them at a time, each row the one-row doors' bits: every row's index heads score the positions
     * older than its window (in the rotary scores' buffer, which is written after); its best SELECTED and its window are its
     * choice, and their rows of the cache and of the rotary keys are gathered; its heads over them as above */
    for (uint64_t b0 = dense; b0 < n; b0 += block) {
        const uint64_t rows = n - b0 < block ? n - b0 : block, older0 = first + b0 + 1u - WN, older_most = older0 + rows - 1u;
        nn->nn__matrix__attention_index_scores((float*)(uintptr_t)(scores_rope), older_most, (const uint16_t*)(uintptr_t)(index_query + 2u * b0 * IH * ID),
                                     (const uint16_t*)(uintptr_t)(index_weights + 2u * b0 * IH), (const uint16_t*)(uintptr_t)(index_keys), IH, ID,
                                     older0, 1u, rows, 1.0f);
        nn->nn__matrix__attention_index_select((uint32_t*)(uintptr_t)(selection), attended_most, (uint32_t*)(uintptr_t)(counts),
                                     (const float*)(uintptr_t)(scores_rope), older_most, K, 1u, older0, rows, WN);
        nn->nn__matrix__attention_index_gather((uint16_t*)(uintptr_t)(gathered), attended_most * SL, (const uint16_t*)(uintptr_t)(cache),
                                     (const uint32_t*)(uintptr_t)(selection), attended_most, (const uint32_t*)(uintptr_t)(counts), attended_most, SL, rows);
        nn->nn__matrix__attention_index_gather((uint16_t*)(uintptr_t)(gathered_rope), attended_most * RD, (const uint16_t*)(uintptr_t)(rope_keys),
                                     (const uint32_t*)(uintptr_t)(selection), attended_most, (const uint32_t*)(uintptr_t)(counts), attended_most, RD, rows);
        nn->nn__matrix__attention_score((float*)(uintptr_t)(scores), heads * attended_most, (const uint16_t*)(uintptr_t)(absorbed + 2u * b0 * heads * SL),
                              heads * SL, (const uint16_t*)(uintptr_t)(gathered), attended_most * SL, (const uint32_t*)(uintptr_t)(counts), heads, 1u,
                              SL, attended_most, rows);
        nn->nn__matrix__attention_score((float*)(uintptr_t)(scores_rope), heads * attended_most, (const uint16_t*)(uintptr_t)(up + 2u * (b0 * QW + heads * PD)),
                              QW, (const uint16_t*)(uintptr_t)(gathered_rope), attended_most * RD, (const uint32_t*)(uintptr_t)(counts), heads, 1u,
                              RD, attended_most, rows);
        nn->nn__vector__add_fp32_fp32_fp32((float*)(uintptr_t)(scores), (float*)(uintptr_t)(scores), (float*)(uintptr_t)(scores_rope),
                              rows * heads * attended_most);
        nn->nn__matrix__attention_softmax_sink((float*)(uintptr_t)(scores), heads * attended_most, (const uint32_t*)(uintptr_t)(counts),
                              (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(SINK)), heads, rows);
        nn->nn__matrix__attention_mix((uint16_t*)(uintptr_t)(attended + 2u * b0 * heads * SL), heads * SL, (const float*)(uintptr_t)(scores),
                            heads * attended_most, (const uint16_t*)(uintptr_t)(gathered), attended_most * SL, (const uint32_t*)(uintptr_t)(counts),
                            heads, 1u, SL, rows, s->over);
    }
    /* every row's latents through their heads' value rows; every row's heads mixed at once, a row the one-row mix's bits
     * — its lengths all `heads`, written where the plain queries were; gated; the output's map */
    nn->nn__matrix__attention_expand((uint16_t*)(uintptr_t)(expanded), (const uint16_t*)(uintptr_t)(attended),
                           (const uint16_t*)(uintptr_t)(expand), heads, VD, SL, PD + VD, PD, n, s->over);
    nn->nn__expert__pairs_rows((uint32_t*)(uintptr_t)(plain), n, 0u, heads, 0u, heads);
    nn->nn__matrix__attention_mix((uint16_t*)(uintptr_t)(mixed), ON, (const float*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(HEAD_MIX)), 0u,
                        (const uint16_t*)(uintptr_t)(expanded), ON, (const uint32_t*)(uintptr_t)(plain), heads, 1u, VD, n, s->over);
    nn->nn__vector__gate_sigmoid((uint16_t*)(uintptr_t)(mixed), (uint16_t*)(uintptr_t)(mixed), (uint16_t*)(uintptr_t)(gate), n * ON, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, mixed_rotated, mixed, n, ON);
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times(s, AI_BAIDU__ERNIE_5_5__LAYER__OUTPUT, mixed_rotated, y, pairs, n, H, ON);
    return 0u;
}

/* The attention site over positions `first … first + n − 1`: every row's streams collapsed and normed, the layer's
 * attention, every row's streams mixed with its answer. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_attention_rows(ai_baidu__ernie_5_5__layer__site* s, uint64_t first, uint64_t n) {
    const uint64_t H = s->hidden;
    if (first + n > AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_V(CONTEXT)) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    if (!ai_baidu__ernie_5_5__layer__zzprivate_mix_fits(s, s->layer_room, AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_MIX_MAP, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_NORM]))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t mix = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, n * AI_BAIDU__ERNIE_5_5__MIX_BYTES), collapsed = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 4u * n * H);
    const uint64_t input = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * H), rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * H), y = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * H);
    const uint64_t pairs = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 8u * n);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    ai_baidu__ernie_5_5__layer__zzprivate_pairs(s, pairs, n);
    ai_baidu__ernie_5_5__layer__zzprivate_collapse_rows(s, s->layer, AI_BAIDU__ERNIE_5_5__LAYER__ATTENTION_MIX_MAP, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ATTENTION_NORM), mix, collapsed, input, n);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, rotated, input, n, H);
    const uint64_t fault = s->sparse ? ai_baidu__ernie_5_5__layer__zzprivate_sparse_rows(s, rotated, first, n, pairs, y) : ai_baidu__ernie_5_5__layer__zzprivate_compressed_rows(s, rotated, first, n, pairs, y);
    if (fault != 0u) return fault;
    ai_baidu__ernie_5_5__layer__zzprivate_post_rows(s, y, mix, n);
    return 0u;
}

/* The experts' site's inputs over the chunk: every row's streams collapsed and normed into `*input`, rotated into
 * `*rotated`, its mix kept in its record of the chunk's EXPERTS_MIX; `*pairs` the chunk's pairs. The scratch starts
 * over: the attention's parts are done with. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_experts_input_rows(ai_baidu__ernie_5_5__layer__site* s, uint64_t n, uint64_t* input, uint64_t* rotated, uint64_t* pairs) {
    const uint64_t H = s->hidden;
    if (!ai_baidu__ernie_5_5__layer__zzprivate_mix_fits(s, s->layer_room, AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_MIX_MAP, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_NORM]))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    s->next = s->work[AI_BAIDU__ERNIE_5_5__WORK__SCRATCH];
    const uint64_t collapsed = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 4u * n * H);
    *input = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * H);
    *rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * H);
    *pairs = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 8u * n);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    ai_baidu__ernie_5_5__layer__zzprivate_pairs(s, *pairs, n);
    ai_baidu__ernie_5_5__layer__zzprivate_collapse_rows(s, s->layer, AI_BAIDU__ERNIE_5_5__LAYER__EXPERTS_MIX_MAP, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(EXPERTS_NORM), AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(EXPERTS_MIX), collapsed, *input, n);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, *rotated, *input, n, H);
    return 0u;
}

/* The gated MLP on the chunk's rotated inputs, a row's answer into its row of `out`: every row's gates, then every row's
 * ups, in one launch; the activation soft-capped; the down. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_gated_rows(ai_baidu__ernie_5_5__layer__site* s, uint64_t rotated, uint64_t out, uint64_t pairs, uint64_t n) {
    const uint64_t H = s->hidden, I = s->inner;
    const uint64_t gate_up = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 4u * n * I), activated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * I);
    const uint64_t activated_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * I);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times_two(s, AI_BAIDU__ERNIE_5_5__LAYER__SHARED_GATE, I, AI_BAIDU__ERNIE_5_5__LAYER__SHARED_UP, I, rotated, gate_up, pairs, n, H);
    s->nn->nn__vector__softcap_silu_multiply((uint16_t*)(uintptr_t)(activated), (uint16_t*)(uintptr_t)(gate_up), 1u, n * I,
                                           s->work_r[AI_BAIDU__ERNIE_5_5__WORK__GATE_CAP], s->work_r[AI_BAIDU__ERNIE_5_5__WORK__UP_CAP], s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, activated_rotated, activated, n, I);
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times(s, AI_BAIDU__ERNIE_5_5__LAYER__SHARED_DOWN, activated_rotated, out, pairs, n, H, I);
    return 0u;
}

/* The layer over positions `first … first + n − 1` up to its experts: the attention site; then every row's input to the
 * experts' site, the shared expert's answers into the chunk's SHARED, each row's latent turned at the start of its handed input,
 * and the routers' choice after it — the weights, then the picks, as nn's rows routine reads them. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_before_rows(ai_baidu__ernie_5_5__layer__site* s, uint64_t first, uint64_t n) {
    const uint64_t H = s->hidden, E = s->experts, LW = s->latent, hand_row = AI_BAIDU__ERNIE_5_5__HAND__ROW(LW, s->top_k);
    if (!nn__primitives__fits(2u * E * H, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__ROUTERS])
     || !nn__primitives__fits(E, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__ROUTER_BIAS])
     || !nn__primitives__fits(E, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__ROUTER_FACTOR]))
        return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_attention_rows(s, first, n);
    if (fault != 0u) return fault;
    uint64_t input = 0u, rotated = 0u, pairs = 0u;
    fault = ai_baidu__ernie_5_5__layer__zzprivate_experts_input_rows(s, n, &input, &rotated, &pairs);
    if (fault != 0u) return fault;
    const uint64_t logits = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 4u * n * E), latent = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * LW);
    const uint64_t latent_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * LW);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    const uint64_t hand = AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(HAND);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_gated_rows(s, rotated, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SHARED), pairs, n);
    if (fault != 0u) return fault;
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times(s, AI_BAIDU__ERNIE_5_5__LAYER__LATENT_IN, rotated, latent, pairs, n, LW, H);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, latent_rotated, latent, n, LW);
    s->nn->nn__matrix__copy((uint16_t*)(uintptr_t)(hand), hand_row / 2u, (const uint16_t*)(uintptr_t)(latent_rotated), LW, LW, n);
    s->nn->nn__expert__multiply_fp16_rows((uint16_t*)(uintptr_t)(logits), (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ROUTERS)),
                                        (const uint16_t*)(uintptr_t)(input), 2u * E, H, n, s->over);
    s->nn->nn__matrix__top_k_scored_pair((uint64_t*)(uintptr_t)(hand + AI_BAIDU__ERNIE_5_5__HAND__PICKS(LW)), 1u, hand_row / 8u,
                                       (uint16_t*)(uintptr_t)(hand + 2u * LW), hand_row / 2u, (const uint16_t*)(uintptr_t)(logits),
                                       (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ROUTER_BIAS)), (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(ROUTER_FACTOR)),
                                       E, s->top_k, NN__VECTOR__SCORE_SIGMOID, n);
    return 0u;
}

/* The layer after its experts over the chunk: every row's sum of `routed` normed, through the latent's map back to the
 * model's width, plus its shared expert's answer; every row's streams mixed with it by the mix the site kept. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_after_rows(ai_baidu__ernie_5_5__layer__site* s, uint64_t routed, uint64_t n) {
    const uint64_t H = s->hidden, LW = s->latent;
    if (!nn__primitives__fits(LW, s->layer_room[AI_BAIDU__ERNIE_5_5__LAYER__LATENT_NORM])) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE;
    const uint64_t normed = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * LW), normed_rotated = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * LW);
    const uint64_t y = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * H), pairs = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 8u * n);
    if (s->short_of_scratch) return AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM;
    ai_baidu__ernie_5_5__layer__zzprivate_pairs(s, pairs, n);
    s->nn->nn__matrix__rmsnorm_fp16_fp16_fp16((uint16_t*)(uintptr_t)(normed), (const uint16_t*)(uintptr_t)(routed),
                        (const uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_L(LATENT_NORM)), LW, n, LW, LW, s->epsilon, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate_rows(s, normed_rotated, normed, n, LW);
    ai_baidu__ernie_5_5__layer__zzprivate_rows_times(s, AI_BAIDU__ERNIE_5_5__LAYER__LATENT_OUT, normed_rotated, y, pairs, n, H, LW);
    s->nn->nn__vector__add_fp16_fp16_fp16((uint16_t*)(uintptr_t)(y), (uint16_t*)(uintptr_t)(y), (uint16_t*)(uintptr_t)(AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(SHARED)), n * H, s->over);
    ai_baidu__ernie_5_5__layer__zzprivate_post_rows(s, y, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(EXPERTS_MIX), n);
    return 0u;
}

/* A layer whose MLP is dense over positions `first … first + n − 1`: the attention site, then the MLP on the experts'
 * site's inputs, every row's streams mixed with its answer. */
static uint64_t ai_baidu__ernie_5_5__layer__zzprivate_dense_rows(ai_baidu__ernie_5_5__layer__site* s, uint64_t first, uint64_t n) {
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_attention_rows(s, first, n);
    if (fault != 0u) return fault;
    uint64_t input = 0u, rotated = 0u, pairs = 0u;
    fault = ai_baidu__ernie_5_5__layer__zzprivate_experts_input_rows(s, n, &input, &rotated, &pairs);
    if (fault != 0u) return fault;
    const uint64_t y = ai_baidu__ernie_5_5__layer__zzprivate_take_bytes(s, 2u * n * s->hidden);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_gated_rows(s, rotated, y, pairs, n);
    if (fault != 0u) return fault;
    ai_baidu__ernie_5_5__layer__zzprivate_post_rows(s, y, AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(EXPERTS_MIX), n);
    return 0u;
}

/* `(ai_baidu__ernie_5_5__before_experts layer state work pos picks)` -> `picks`: the layer at `pos` up to its experts —
 * the attention site, the experts' site's handed input, the shared expert's answer — and the router's choice in `picks`. */
static sys__heap_node ai_baidu__ernie_5_5__before_experts__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[3].dtype != SYS__KIND__VALUE_INT || !sys__heap_node__carries_reference(argv[4].dtype) || !sys__node_array__is(argv[4].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_baidu__ernie_5_5__layer__site site;
    ai_baidu__ernie_5_5__layer__site* s = &site;
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_read(argv, ctx, s);
    if (fault != 0u) return sys__engine__abi__error(fault);
    if (sys__node_array__length(argv[4].args[0]) < s->top_k) return sys__engine__abi__error(AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_before(s, ctx, argv[3].args[0], argv[4].args[0]);
    return fault != 0u ? sys__engine__abi__error(fault) : nn_abi__answer__operand(&argv[4]);
}

/* `(ai_baidu__ernie_5_5__before_experts_rows layer state work first n)` -> `work`: positions `first … first + n − 1`
 * up to the layer's experts, `work` a chunk's table: each row's handed input with its picks in it, as `experts_rows` reads them. */
static sys__heap_node ai_baidu__ernie_5_5__before_experts_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[3].dtype != SYS__KIND__VALUE_INT || argv[4].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_baidu__ernie_5_5__layer__site site;
    ai_baidu__ernie_5_5__layer__site* s = &site;
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_read(argv, ctx, s);
    if (fault != 0u) return sys__engine__abi__error(fault);
    ai_baidu__ernie_5_5__layer__chunk chunk;
    if (!ai_baidu__ernie_5_5__layer__zzprivate_chunk(s, argv[4].args[0], &chunk)) return sys__engine__abi__error(AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_before_rows(s, argv[3].args[0], argv[4].args[0]);
    if (fault != 0u) return sys__engine__abi__error(fault);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(ai_baidu__ernie_5_5__after_experts layer state work routed)` -> `routed`: the layer after its experts — their sum
 * back to the model's width with the shared expert's answer, the streams mixed with it. */
static sys__heap_node ai_baidu__ernie_5_5__after_experts__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t routed = 0, room = 0;
    if (!nn__primitives__room(&argv[3], &routed, &room)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_baidu__ernie_5_5__layer__site site;
    ai_baidu__ernie_5_5__layer__site* s = &site;
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_read(argv, ctx, s);
    if (fault != 0u) return sys__engine__abi__error(fault);
    if (!nn__primitives__fits(s->latent, room)) return sys__engine__abi__error(AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_after(s, routed);
    return fault != 0u ? sys__engine__abi__error(fault) : nn_abi__answer__operand(&argv[3]);
}

/* `(ai_baidu__ernie_5_5__after_experts_rows layer state work routed n)` -> `routed`: the same for a chunk's `n`
 * positions, `work` its table and `routed` a row of the latent a position. */
static sys__heap_node ai_baidu__ernie_5_5__after_experts_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t routed = 0, room = 0;
    if (!nn__primitives__room(&argv[3], &routed, &room) || argv[4].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_baidu__ernie_5_5__layer__site site;
    ai_baidu__ernie_5_5__layer__site* s = &site;
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_read(argv, ctx, s);
    if (fault != 0u) return sys__engine__abi__error(fault);
    ai_baidu__ernie_5_5__layer__chunk chunk;
    if (!ai_baidu__ernie_5_5__layer__zzprivate_chunk(s, argv[4].args[0], &chunk) || !nn__primitives__fits(argv[4].args[0] * s->latent, room))
        return sys__engine__abi__error(AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_after_rows(s, routed, argv[4].args[0]);
    if (fault != 0u) return sys__engine__abi__error(fault);
    return nn_abi__answer__operand(&argv[3]);
}

/* `(ai_baidu__ernie_5_5__dense_layer layer state work pos)` -> `work`: a layer whose MLP is dense — the attention site
 * at `pos`, then the MLP on the experts' site's input, the streams mixed with its answer. */
static sys__heap_node ai_baidu__ernie_5_5__dense_layer__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[3].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_baidu__ernie_5_5__layer__site site;
    ai_baidu__ernie_5_5__layer__site* s = &site;
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_read(argv, ctx, s);
    if (fault != 0u) return sys__engine__abi__error(fault);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_dense(s, argv[3].args[0]);
    return fault != 0u ? sys__engine__abi__error(fault) : nn_abi__answer__operand(&argv[2]);
}

/* `(ai_baidu__ernie_5_5__dense_layer_rows layer state work first n)` -> `work`: the same for positions `first … first
 * + n − 1`, `work` a chunk's table. */
static sys__heap_node ai_baidu__ernie_5_5__dense_layer_rows__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 5u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[3].dtype != SYS__KIND__VALUE_INT || argv[4].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_baidu__ernie_5_5__layer__site site;
    ai_baidu__ernie_5_5__layer__site* s = &site;
    uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_read(argv, ctx, s);
    if (fault != 0u) return sys__engine__abi__error(fault);
    ai_baidu__ernie_5_5__layer__chunk chunk;
    if (!ai_baidu__ernie_5_5__layer__zzprivate_chunk(s, argv[4].args[0], &chunk)) return sys__engine__abi__error(AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM);
    fault = ai_baidu__ernie_5_5__layer__zzprivate_dense_rows(s, argv[3].args[0], argv[4].args[0]);
    if (fault != 0u) return sys__engine__abi__error(fault);
    return nn_abi__answer__operand(&argv[2]);
}

/* `(ai_baidu__ernie_5_5__head work head logits)` -> `logits`: the streams collapsed by the head's map and normed, through
 * the vocabulary's matrix, each logit bent by multimax. */
static sys__heap_node ai_baidu__ernie_5_5__head__zzabi_apply(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    uint64_t logits = 0, room = 0;
    if (!sys__heap_node__carries_reference(argv[0].dtype) || !sys__node_array__is(argv[0].args[0])
     || !sys__heap_node__carries_reference(argv[1].dtype) || !sys__node_array__is(argv[1].args[0])
     || !nn__primitives__room(&argv[2], &logits, &room))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    ai_baidu__ernie_5_5__layer__site site;
    ai_baidu__ernie_5_5__layer__site* s = &site;
    const uint64_t fault = ai_baidu__ernie_5_5__layer__zzprivate_read_work(argv[0].args[0], ctx, s);
    if (fault != 0u) return sys__engine__abi__error(fault);
    uint64_t head[AI_BAIDU__ERNIE_5_5__HEAD__TABLE], head_room[AI_BAIDU__ERNIE_5_5__HEAD__TABLE], head_v[AI_BAIDU__ERNIE_5_5__HEAD__TABLE];
    float none[AI_BAIDU__ERNIE_5_5__HEAD__TABLE];
    if (!nn__primitives__table(argv[1].args[0], AI_BAIDU__ERNIE_5_5__HEAD__PLANES, AI_BAIDU__ERNIE_5_5__HEAD__TABLE, AI_BAIDU__ERNIE_5_5__HEAD__TABLE,
                               head, head_room, head_v, none))
        return sys__engine__abi__error(AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE);
    const uint64_t H = s->hidden, V = head_v[AI_BAIDU__ERNIE_5_5__HEAD__VOCABULARY];
    if (V == 0u || V > (1ull << 24) || !nn__primitives__fits(V, room) || !nn__primitives__fits(8u, head_room[AI_BAIDU__ERNIE_5_5__HEAD__KNEES])
     || !ai_baidu__ernie_5_5__layer__zzprivate_mix_fits(s, head_room, AI_BAIDU__ERNIE_5_5__HEAD__MIX_MAP, head_room[AI_BAIDU__ERNIE_5_5__HEAD__NORM]))
        return sys__engine__abi__error(AI_BAIDU__ERNIE_5_5__LAYER__FAULT_TABLE);
    const uint64_t collapsed = ai_baidu__ernie_5_5__layer__zzprivate_take(s, 2u * H), normed = ai_baidu__ernie_5_5__layer__zzprivate_take(s, H);
    const uint64_t rotated = ai_baidu__ernie_5_5__layer__zzprivate_take(s, H);
    if (s->short_of_scratch) return sys__engine__abi__error(AI_BAIDU__ERNIE_5_5__LAYER__FAULT_ROOM);
    ai_baidu__ernie_5_5__layer__zzprivate_collapse(s, head, AI_BAIDU__ERNIE_5_5__HEAD__MIX_MAP, head[AI_BAIDU__ERNIE_5_5__HEAD__NORM],
                                                   AI_BAIDU__ERNIE_5_5__LAYER__ZZPRIVATE_W(ATTENTION_MIX), collapsed, normed);
    ai_baidu__ernie_5_5__layer__zzprivate_rotate(s, rotated, normed, H);
    s->nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16((uint16_t*)(uintptr_t)(logits), (const uint8_t*)(uintptr_t)head[AI_BAIDU__ERNIE_5_5__HEAD__CODES],
                              head_room[AI_BAIDU__ERNIE_5_5__HEAD__CODES], (const uint8_t*)(uintptr_t)head[AI_BAIDU__ERNIE_5_5__HEAD__SCALES],
                              head_room[AI_BAIDU__ERNIE_5_5__HEAD__SCALES], (uint16_t*)(uintptr_t)(rotated),
                              head_v[AI_BAIDU__ERNIE_5_5__HEAD__BITS], V, H, s->over);
    s->nn->nn__vector__multimax((uint16_t*)(uintptr_t)(logits), (uint16_t*)(uintptr_t)(logits),
                      (uint16_t*)(uintptr_t)(head[AI_BAIDU__ERNIE_5_5__HEAD__KNEES]), V, s->over);
    return nn_abi__answer__operand(&argv[2]);
}

SYS__ENGINE__ABI__BRIDGE(ai_baidu__ernie_5_5__before_experts__zzabi_adapter, ai_baidu__ernie_5_5__before_experts__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_baidu__ernie_5_5__after_experts__zzabi_adapter, ai_baidu__ernie_5_5__after_experts__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_baidu__ernie_5_5__dense_layer__zzabi_adapter, ai_baidu__ernie_5_5__dense_layer__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_baidu__ernie_5_5__head__zzabi_adapter, ai_baidu__ernie_5_5__head__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_baidu__ernie_5_5__before_experts_rows__zzabi_adapter, ai_baidu__ernie_5_5__before_experts_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_baidu__ernie_5_5__after_experts_rows__zzabi_adapter, ai_baidu__ernie_5_5__after_experts_rows__zzabi_apply)
SYS__ENGINE__ABI__BRIDGE(ai_baidu__ernie_5_5__dense_layer_rows__zzabi_adapter, ai_baidu__ernie_5_5__dense_layer_rows__zzabi_apply)

#endif /* SILVANN__PACKAGES_AI_BAIDU__ERNIE_5_5_CPU_OPCODES_LAYER__ABI_CUH */
