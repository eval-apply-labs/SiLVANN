#ifndef SILVANN__PACKAGES_NN_CPU_ROUTED__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_ROUTED__HEADER_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "../contracts/abi/gpu.cuh"          /* the shape of nn's door table */
#include "expert__header.cuh"                 /* where an expert's slot is, the loader, the tier */
#include "../contracts/objects/routed.cuh"    /* what a model's verb hands these */

/* ══ ⭐⭐ A MODEL'S ROUTED EXPERTS, AS nn RUNS THEM — the three a model's experts verbs call ═════════════════════════════
 *   top_k     the router's `k` largest of `n` logits — σ + `bias` where `bias` is not 0, its weights σ normalised and
 *             times `scale` — into the first `k` elements of the node array `picks` (and into `chosen`, where it is not
 *             0), their weights into `weights`. The card writes the nodes itself where the heap is registered with it,
 *             and a card buffer lands them otherwise. Waits for the card: the picks are what comes next.
 *   position  one position's picks this worker holds into `routed = Σ w_j · down_j(act(gate_up_j(x)))`, `x` and the
 *             weights the hand's — and 0 where it holds none. The picks in memory are computed while the rest arrive
 *             (read into a slot where the slots are a cache, a mapped file's pages started), and every pick's down is
 *             summed in ascending expert index: the order the experts arrived in changes nothing in the sum. With a card's tier
 *             (`tier` not 0) the picks it holds are computed here and marked held — their number plus `experts` — for
 *             the other workers to skip. `done`, where it is not 0, says what was computed, for a model's mask.
 *   rows      the same over a chunk's `n` hand rows, EXPERT-MAJOR: every expert the chunk used runs once over the rows
 *             that picked it; where the slots are a cache a batch at a time, the next batch read while one computes,
 *             from the least picked to the most (so the most used are the most recent when it ends); where they are a
 *             mapped file the ones in memory first. Each pick's down lands in a sum of its own and a row's are added
 *             in ascending expert index at the end, so the answer is the same whatever order the experts ran in. With a tier, only
 *             the picks marked held are this worker's, four experts a batch, each waited for only while its copy is on
 *             its way. `mask`, where it is not 0, is handed the picks before the rows are summed.
 * ⭐ THE PICKS IN ASCENDING EXPERT INDEX (src/docs/design/pending/integer_experts.md §2; NN-290, ⚖ 2026-12-18 exact's
 *   as A's): a position's downs are summed, and a row's sums laid out, by the experts' index — exact's and A's, on every
 *   side and in both forms one order.
 *   With `apart` (A's) each worker keeps its picks apart — `position` a pick's value (its dot times its scales, before
 *   its weight) in a slot a pick at `routed` (K·H floats, the pick's place in the hand its slot) and its weight beside
 *   the slots (K floats more, at K·H), `rows` a slot a row's pick (n·K·H floats, a row's picks by index, each its
 *   product with its weight) — and one worker sums every worker's after: `sum` and `rows_sum`, `others` (0 none) another
 *   worker's slots of the same shape, each slot and weight filled by one of the two. The answer is the one-worker
 *   sum's to the bit.
 * Each answers 0, or the fault to answer with. */
static uint64_t nn__routed__top_k(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights, uint64_t logits,
                                  uint64_t bias, float scale, uint64_t n, uint64_t k, uint64_t* chosen);
/* `top_k` with the router's score named (▶ `NN__VECTOR__SCORE_*`), or `NN__ROUTED__BIASED` for GLM's sigmoid door */
#define NN__ROUTED__BIASED (~0ull)
static uint64_t nn__routed__top_k_scored(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights,
                                         uint64_t logits, uint64_t bias, float scale, uint64_t n, uint64_t k, uint64_t score,
                                         uint64_t* chosen);
/* `top_k_scored` over two routers' logits — `logits` the first's `n`, then the second's — an expert's score their scores'
 *   sum and each weight times its expert's `factor` (▶ `nn__vector__top_k_scored_pair`) */
static uint64_t nn__routed__top_k_scored_pair(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights,
                                              uint64_t logits, uint64_t bias, uint64_t factor, uint64_t n, uint64_t k,
                                              uint64_t score, uint64_t* chosen);
/* ⭐ A GUESS OF ANOTHER LAYER'S PICKS (NN-138): `top_k_scored` into `picks` — its `k` the guess's width, the likeliest
 *   first — launched and not waited for where the picks are the card's view of the heap, so the router's own pick after it
 *   waits for both; elsewhere waited for as `top_k` is. */
static uint64_t nn__routed__guess(sys__engine__ctx* ctx, const nn__dispatcher* nn, uint64_t picks, uint64_t weights, uint64_t logits,
                                  uint64_t bias, float scale, uint64_t n, uint64_t k, uint64_t score);
static uint64_t nn__routed__visit(sys__engine__ctx* ctx, const nn__routed* r, uint64_t picks, const nn__expert_tier* tier);
static uint64_t nn__routed__position(sys__engine__ctx* ctx, const nn__dispatcher* nn, const nn__routed* r, uint64_t hand,
                                     uint64_t picks, const nn__expert_tier* tier, uint64_t routed, nn__routed__done* done);
static uint64_t nn__routed__rows(sys__engine__ctx* ctx, const nn__dispatcher* nn, const nn__routed* r, uint64_t hands, uint64_t n,
                                 const nn__expert_tier* tier, uint64_t routed, nn__routed__rows_mask mask, void* model);
static uint64_t nn__routed__sum(sys__engine__ctx* ctx, const nn__dispatcher* nn, const nn__routed* r, uint64_t products, uint64_t others,
                                uint64_t picks, uint64_t routed);
static uint64_t nn__routed__rows_sum(sys__engine__ctx* ctx, const nn__dispatcher* nn, const nn__routed* r, uint64_t products,
                                     uint64_t others, uint64_t n, uint64_t routed);

#endif /* SILVANN__PACKAGES_NN_CPU_ROUTED__HEADER_CUH */
