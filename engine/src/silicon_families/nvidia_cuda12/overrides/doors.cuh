#ifndef SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_DOORS_CUH
#define SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_DOORS_CUH
/* ══ THE OVERRIDES, INTO nn's TABLE — nvidia_cuda12 ═══════════════════════════════════════════════════════════════════
 * Each door the files beside this run faster, in its place in nn's table; every other door stays nn's generic one. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "turboquant.cuh"
#include "hadamard.cuh"
#include "deltanet.cuh"
#include "attention.cuh"
#include "result.cuh"
#include "expert.cuh"
#include "conv.cuh"
#include "vector.cuh"
#include "primitives.cuh"
#include "index.cuh"
#include "kda.cuh"
#include "hyper.cuh"
#include "gated.cuh"
#include "int8_fast.cuh"

/* Into nn's table, once, when the family is first asked for it. */
static inline void nvidia_cuda12__override_doors(nn__dispatcher* nn) {
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16            = nn_nvidia_cuda12__vector__matrix_multiply_vector_tq_tqfp16_fp16_armed;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16     = nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16_armed;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16 = nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16_armed;
    nn->nn__vector__products_tq_tqfp16_fp16 = nn_nvidia_cuda12__vector__products_tq_tqfp16_fp16;
    nn->nn__vector__products = nn_nvidia_cuda12__vector__products;
    nn->nn__vector__hadamard_rotate      = nn_nvidia_cuda12__vector__hadamard_rotate;
    nn->nn__vector__hadamard_blocks      = nn_nvidia_cuda12__vector__hadamard_blocks;
    nn->nn__matrix__hadamard_ladder = nn_nvidia_cuda12__matrix__hadamard_ladder;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate_silu       = nn_nvidia_cuda12__matrix__delta_update_readout_rmsnorm_gate_silu;
    nn->nn__vector__delta_update_readout_rmsnorm_gate        = nn_nvidia_cuda12__vector__delta_update_readout_rmsnorm_gate;
    nn->nn__matrix__attention_causal_scores_grouped = nn_nvidia_cuda12__matrix__attention_causal_scores_grouped;
    nn->nn__matrix__attention_causal_mix            = nn_nvidia_cuda12__matrix__attention_causal_mix;
    nn->nn__matrix__attention_causal_scores         = nn_nvidia_cuda12__matrix__attention_causal_scores;
    nn->nn__vector__attention_scores                = nn_nvidia_cuda12__vector__attention_scores;
    nn->nn__vector__attention_mix                   = nn_nvidia_cuda12__vector__attention_mix;
    nn->nn__vector__attention_weights               = nn_nvidia_cuda12__vector__attention_weights;
    nn->nn__vector__attention_residual_mix          = nn_nvidia_cuda12__vector__attention_residual_mix;
    nn->nn__vector__attention_weights_tq            = nn_nvidia_cuda12__vector__attention_weights_tq;
    nn->nn__vector__attention_softmax_sink_bias     = nn_nvidia_cuda12__vector__attention_softmax_sink_bias;
    nn->nn__vector__attention_residual_sink_bias    = nn_nvidia_cuda12__vector__attention_residual_sink_bias;
    nn->nn__matrix__attention_window_softmax        = nn_nvidia_cuda12__matrix__attention_window_softmax;
    nn->nn__vector__attention_softmax_sink          = nn_nvidia_cuda12__vector__attention_softmax_sink;
    nn->nn__matrix__attention_softmax_sink          = nn_nvidia_cuda12__matrix__attention_softmax_sink;
    nn->nn__matrix__attention_softmax               = nn_nvidia_cuda12__matrix__attention_softmax;
    nn->nn__matrix__attention_causal_softmax        = nn_nvidia_cuda12__matrix__attention_causal_softmax;
    nn->nn__matrix__attention_softmax_lengths       = nn_nvidia_cuda12__matrix__attention_softmax_lengths;
    nn->nn__vector__attention_residual_mix_tq       = nn_nvidia_cuda12__vector__attention_residual_mix_tq;
    nn->nn__matrix__attention_weights          = nn_nvidia_cuda12__matrix__attention_weights;
    nn->nn__matrix__attention_residual_mix     = nn_nvidia_cuda12__matrix__attention_residual_mix;
    nn->nn__matrix__attention_weights_tq       = nn_nvidia_cuda12__matrix__attention_weights_tq;
    nn->nn__matrix__attention_residual_mix_tq  = nn_nvidia_cuda12__matrix__attention_residual_mix_tq;
    nn->nn__matrix__attention_set                   = nn_nvidia_cuda12__matrix__attention_set;
    nn->nn__matrix__attention_limits                = nn_nvidia_cuda12__matrix__attention_limits;
    nn->nn__result__argmax_fp16               = nn_nvidia_cuda12__result__argmax_fp16;
    nn->nn__expert__rows          = nn_nvidia_cuda12__expert__rows_armed;
    nn->nn__expert__rows_sum      = nn_nvidia_cuda12__expert__rows_sum_armed;
    nn->nn__expert__rows_sum_grouped = nn_nvidia_cuda12__expert__rows_sum_grouped_armed;
    nn->nn__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16 = nn_nvidia_cuda12__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16 = nn_nvidia_cuda12__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_fast_int8_tq8 = nn_nvidia_cuda12__expert__rows_sum_fast_int8_tq8;
    nn->nn__expert__rows_sum_fast_int8_tq4 = nn_nvidia_cuda12__expert__rows_sum_fast_int8_tq4;
    nn->nn__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16 = nn_nvidia_cuda12__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16 = nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16 = nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16        = nn_nvidia_cuda12__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16_armed;
    nn->nn__expert__rows_reduce   = nn_nvidia_cuda12__expert__rows_reduce;
    nn->nn__matrix__matrix_multiply_fast_fp16_fp16_fp16 = nn_nvidia_cuda12__matrix__matrix_multiply_fast_fp16_fp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_tq8_tqfp16_fp16 = nn_nvidia_cuda12__matrix__matrix_multiply_fast_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_tq4_tqfp16_fp16 = nn_nvidia_cuda12__matrix__matrix_multiply_fast_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_fast_tq8 = nn_nvidia_cuda12__expert__rows_sum_fast_tq8;
    nn->nn__expert__rows_sum_fast_tq4 = nn_nvidia_cuda12__expert__rows_sum_fast_tq4;
    nn->nn__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16 = nn_nvidia_cuda12__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16;
    nn->nn__convolution__unfold_rows          = nn_nvidia_cuda12__convolution__unfold_rows;
    nn->nn__convolution__step_rows    = nn_nvidia_cuda12__convolution__step_rows;
    nn->nn__vector__top_k         = nn_nvidia_cuda12__vector__top_k;
    nn->nn__vector__top_k_scored  = nn_nvidia_cuda12__vector__top_k_scored;
    nn->nn__vector__top_k_biased  = nn_nvidia_cuda12__vector__top_k_biased;
    nn->nn__vector__sum           = nn_nvidia_cuda12__vector__sum;
    nn->nn__vector__rmsnorm_fp32_fp16_fp16         = nn_nvidia_cuda12__vector__rmsnorm_fp32_fp16_fp16;
    nn->nn__matrix__attention_kimi_delta_step_decayed             = nn_nvidia_cuda12__matrix__attention_kimi_delta_step_decayed;
    nn->nn__vector__attention_kimi_delta_step                      = nn_nvidia_cuda12__vector__attention_kimi_delta_step;
    nn->nn__vector__attention_hyper_connection_logits                  = nn_nvidia_cuda12__vector__attention_hyper_connection_logits;
    nn->nn__vector__attention_hyper_connection_logits_fp32             = nn_nvidia_cuda12__vector__attention_hyper_connection_logits_fp32;
    nn->nn__matrix__attention_hyper_connection_logits                  = nn_nvidia_cuda12__matrix__attention_hyper_connection_logits;
    nn->nn__matrix__attention_hyper_connection_logits_fp32             = nn_nvidia_cuda12__matrix__attention_hyper_connection_logits_fp32;
    nn->nn__expert__multiply_fp16                                      = nn_nvidia_cuda12__expert__multiply_fp16;
    nn->nn__expert__multiply_fp16_rows                                 = nn_nvidia_cuda12__expert__multiply_fp16_rows;
    nn->nn__vector__layernorm                                          = nn_nvidia_cuda12__vector__layernorm;
    nn->nn__matrix__layernorm                                          = nn_nvidia_cuda12__matrix__layernorm;
    nn->nn__vector__attention_hyper_connection_pre                     = nn_nvidia_cuda12__vector__attention_hyper_connection_pre;
    nn->nn__vector__attention_hyper_connection_pre_fp32                = nn_nvidia_cuda12__vector__attention_hyper_connection_pre_fp32;
    nn->nn__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16      = nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16  = nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16 = nn_nvidia_cuda12__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16      = nn_nvidia_cuda12__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_int8_tq4                                       = nn_nvidia_cuda12__expert__rows_sum_int8_tq4;
    nn->nn__vector__attention_hyper_connection_post                    = nn_nvidia_cuda12__vector__attention_hyper_connection_post;
    nn->nn__vector__attention_hyper_connection_post_fp32               = nn_nvidia_cuda12__vector__attention_hyper_connection_post_fp32;
    nn->nn__matrix__attention_hyper_connection_post                    = nn_nvidia_cuda12__matrix__attention_hyper_connection_post;
    nn->nn__matrix__attention_hyper_connection_post_fp32               = nn_nvidia_cuda12__matrix__attention_hyper_connection_post_fp32;
    nn->nn__vector__engram_gate_fp32                                   = nn_nvidia_cuda12__vector__engram_gate_fp32;
    nn->nn__vector__attention_index_scores                  = nn_nvidia_cuda12__vector__attention_index_scores;
    nn->nn__matrix__attention_index_scores             = nn_nvidia_cuda12__matrix__attention_index_scores;
    nn->nn__vector__attention_index_select                  = nn_nvidia_cuda12__vector__attention_index_select;
    nn->nn__matrix__attention_index_select             = nn_nvidia_cuda12__matrix__attention_index_select;
    nn->nn__matrix__attention_index_gather             = nn_nvidia_cuda12__matrix__attention_index_gather;
    nn->nn__vector__attention_score      = nn_nvidia_cuda12__vector__attention_score;
    nn->nn__matrix__attention_score = nn_nvidia_cuda12__matrix__attention_score;
    nn->nn__matrix__attention_mix            = nn_nvidia_cuda12__matrix__attention_mix;
    nn->nn__matrix__attention_window_scores       = nn_nvidia_cuda12__matrix__attention_window_scores;
    nn->nn__matrix__attention_window_mix          = nn_nvidia_cuda12__matrix__attention_window_mix;
    nn->nn__vector__attention_absorb              = nn_nvidia_cuda12__vector__attention_absorb;
    nn->nn__matrix__attention_absorb         = nn_nvidia_cuda12__matrix__attention_absorb;
    nn->nn__vector__attention_expand              = nn_nvidia_cuda12__vector__attention_expand;
    nn->nn__matrix__attention_expand         = nn_nvidia_cuda12__matrix__attention_expand;
    nn->nn__vector__attention_states              = nn_nvidia_cuda12__vector__attention_states;
    nn->nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16  = nn_nvidia_cuda12__matrix__matrix_multiply_grouped_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16 = nn_nvidia_cuda12__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16 = nn_nvidia_cuda12__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16      = nn_nvidia_cuda12__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16;
    nn->nn__vector__rmsnorm_fp16_fp16_fp16                   = nn_nvidia_cuda12__vector__rmsnorm_fp16_fp16_fp16;
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16              = nn_nvidia_cuda12__matrix__rmsnorm_fp16_fp16_fp16;
    nn->nn__vector__rmsnorm_pair_hadamard_rotate       = nn_nvidia_cuda12__vector__rmsnorm_pair_hadamard_rotate;
    nn->nn__matrix__rmsnorm_fp32_fp16_fp16         = nn_nvidia_cuda12__matrix__rmsnorm_fp32_fp16_fp16;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate       = nn_nvidia_cuda12__matrix__delta_update_readout_rmsnorm_gate;
    nn->nn__matrix__deltanet_gates       = nn_nvidia_cuda12__matrix__deltanet_gates;
    nn->nn__vector__scale_silu_hadamard_rotate                = nn_nvidia_cuda12__vector__scale_silu_hadamard_rotate;
    nn->nn__vector__gate_sigmoid_mean                = nn_nvidia_cuda12__vector__gate_sigmoid_mean;
    nn->nn__vector__attention_merge           = nn_nvidia_cuda12__vector__attention_merge;
    nn->nn__vector__penalize           = nn_nvidia_cuda12__vector__penalize;
}

#endif /* SILVANN__SILICON_FAMILIES_NVIDIA_CUDA12_OVERRIDES_DOORS_CUH */
