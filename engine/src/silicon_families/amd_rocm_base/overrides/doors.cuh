#ifndef SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_DOORS_CUH
#define SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_DOORS_CUH
/* ══ THE OVERRIDES, INTO nn's TABLE — amd_rocm_base ════════════════════════════════════════════════════════════════
 * Each door the files beside this run faster, in its place in nn's table; every other door stays nn's generic one. */

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "turboquant.cuh"
#include "hadamard.cuh"
#include "attention.cuh"
#include "deltanet.cuh"
#include "expert.cuh"
#include "primitives.cuh"
#include "result.cuh"
#include "vector.cuh"
#include "hyper.cuh"
#include "index.cuh"
#include "kda.cuh"
#include "convolution.cuh"
#include "int8.cuh"
#include "fast.cuh"
#include "arms.cuh"

/* Into nn's table, once, when the family is first asked for it. */
static inline void amd_rocm_base__override_doors(nn__dispatcher* nn) {
    nn->nn__vector__matrix_multiply_vector_tq_tqfp16_fp16      = nn_amd_rocm_base__vector__matrix_multiply_vector_arm;
    nn->nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16 = nn_amd_rocm_base__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16;
    nn->nn__vector__hadamard_blocks              = nn_amd_rocm_base__vector__hadamard_blocks;
    nn->nn__vector__attention_weights            = nn_amd_rocm_base__vector__attention_weights;
    nn->nn__vector__attention_residual_mix       = nn_amd_rocm_base__vector__attention_residual_mix;
    nn->nn__vector__attention_scores             = nn_amd_rocm_base__vector__attention_scores;
    nn->nn__vector__attention_mix                = nn_amd_rocm_base__vector__attention_mix;
    nn->nn__matrix__attention_causal_mix         = nn_amd_rocm_base__matrix__attention_causal_mix;
    nn->nn__matrix__attention_softmax            = nn_amd_rocm_base__matrix__attention_softmax;
    nn->nn__matrix__attention_causal_softmax     = nn_amd_rocm_base__matrix__attention_causal_softmax;
    nn->nn__matrix__attention_softmax_lengths    = nn_amd_rocm_base__matrix__attention_softmax_lengths;
    nn->nn__vector__attention_softmax_sink_bias  = nn_amd_rocm_base__vector__attention_softmax_sink_bias;
    nn->nn__vector__attention_softmax_sink       = nn_amd_rocm_base__vector__attention_softmax_sink;
    nn->nn__matrix__attention_softmax_sink       = nn_amd_rocm_base__matrix__attention_softmax_sink;
    nn->nn__vector__attention_residual_sink_bias = nn_amd_rocm_base__vector__attention_residual_sink_bias;
    nn->nn__matrix__attention_window_softmax     = nn_amd_rocm_base__matrix__attention_window_softmax;
    nn->nn__matrix__attention_causal_scores_grouped = nn_amd_rocm_base__matrix__attention_causal_scores_grouped;
    nn->nn__vector__attention_score     = nn_amd_rocm_base__vector__attention_score;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate_silu               = nn_amd_rocm_base__matrix__delta_update_readout_rmsnorm_gate_silu;
    nn->nn__matrix__delta_update_readout_rmsnorm_gate          = nn_amd_rocm_base__matrix__delta_update_readout_rmsnorm_gate;
    nn->nn__vector__delta_update_readout_rmsnorm_gate                = nn_amd_rocm_base__vector__delta_update_readout_rmsnorm_gate;
    nn->nn__matrix__deltanet_gates          = nn_amd_rocm_base__matrix__deltanet_gates;
    nn->nn__vector__hadamard_rotate      = nn_amd_rocm_base__vector__hadamard_rotate;
    nn->nn__vector__matrix_multiply_vector_grouped_tq_tqfp16_fp16     = nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_arm;
    nn->nn__matrix__matrix_multiply_grouped_tq_tqfp16_fp16   = nn_amd_rocm_base__matrix__matrix_multiply_grouped_arm;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_tq_tqfp16_fp16 = nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_arm;
    nn->nn__vector__products_tq_tqfp16_fp16 = nn_amd_rocm_base__vector__products_tq_tqfp16_fp16;
    nn->nn__vector__products = nn_amd_rocm_base__vector__products;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16 = nn_amd_rocm_base__matrix__matrix_multiply_grouped_sum_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16 = nn_amd_rocm_base__matrix__matrix_multiply_grouped_sum_tq4_tqfp16_fp16;
    nn->nn__expert__rows          = nn_amd_rocm_base__expert__rows_arm;
    nn->nn__expert__multiply_fp16 = nn_amd_rocm_base__expert__multiply_fp16;
    nn->nn__expert__rows_sum      = nn_amd_rocm_base__expert__rows_sum_arm;
    nn->nn__matrix__matrix_multiply_grouped_pairs_tq_tqfp16_fp16        = nn_amd_rocm_base__matrix__matrix_multiply_grouped_pairs_arm;
    nn->nn__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16     = nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16 = nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_int8_tq4_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16 = nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_products_int8_tq4_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16 = nn_amd_rocm_base__matrix__matrix_multiply_grouped_pairs_int8_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_int8_tq4                                       = nn_amd_rocm_base__expert__rows_sum_int8_tq4;
    nn->nn__vector__rmsnorm_fp16_fp16_fp16              = nn_amd_rocm_base__vector__rmsnorm_fp16_fp16_fp16;
    nn->nn__matrix__rmsnorm_fp16_fp16_fp16         = nn_amd_rocm_base__matrix__rmsnorm_fp16_fp16_fp16;
    nn->nn__vector__rmsnorm_hadamard_rotate       = nn_amd_rocm_base__vector__rmsnorm_hadamard_rotate;
    nn->nn__vector__rmsnorm_pair_hadamard_rotate  = nn_amd_rocm_base__vector__rmsnorm_pair_hadamard_rotate;
    nn->nn__vector__rmsnorm_fp32_fp16_fp16         = nn_amd_rocm_base__vector__rmsnorm_fp32_fp16_fp16;
    nn->nn__matrix__rmsnorm_fp32_fp16_fp16    = nn_amd_rocm_base__matrix__rmsnorm_fp32_fp16_fp16;
    nn->nn__vector__scale_silu_hadamard_rotate           = nn_amd_rocm_base__vector__scale_silu_hadamard_rotate;
    nn->nn__vector__gate_sigmoid_mean           = nn_amd_rocm_base__vector__gate_sigmoid_mean;
    nn->nn__result__argmax_fp16               = nn_amd_rocm_base__result__argmax_fp16;
    nn->nn__vector__top_k         = nn_amd_rocm_base__vector__top_k;
    nn->nn__vector__penalize      = nn_amd_rocm_base__vector__penalize;
    nn->nn__vector__top_k_scored  = nn_amd_rocm_base__vector__top_k_scored;
    nn->nn__vector__top_k_biased  = nn_amd_rocm_base__vector__top_k_biased;
    nn->nn__vector__hadamard_rotate_multiply_gate_tanh = nn_amd_rocm_base__vector__hadamard_rotate_multiply_gate_tanh;
    nn->nn__vector__sum           = nn_amd_rocm_base__vector__sum;
    nn->nn__vector__attention_merge      = nn_amd_rocm_base__vector__attention_merge;
    nn->nn__vector__attention_weights_tq      = nn_amd_rocm_base__vector__attention_weights_tq;
    nn->nn__vector__attention_residual_mix_tq = nn_amd_rocm_base__vector__attention_residual_mix_tq;
    nn->nn__matrix__attention_set             = nn_amd_rocm_base__matrix__attention_set;
    nn->nn__matrix__attention_limits          = nn_amd_rocm_base__matrix__attention_limits;
    nn->nn__matrix__hadamard_ladder      = nn_amd_rocm_base__matrix__hadamard_ladder;
    nn->nn__vector__attention_hyper_connection_logits              = nn_amd_rocm_base__vector__attention_hyper_connection_logits;
    nn->nn__vector__attention_hyper_connection_logits_fp32         = nn_amd_rocm_base__vector__attention_hyper_connection_logits_fp32;
    nn->nn__vector__attention_hyper_connection_pre                 = nn_amd_rocm_base__vector__attention_hyper_connection_pre;
    nn->nn__vector__attention_hyper_connection_pre_fp32            = nn_amd_rocm_base__vector__attention_hyper_connection_pre_fp32;
    nn->nn__vector__attention_hyper_connection_post                = nn_amd_rocm_base__vector__attention_hyper_connection_post;
    nn->nn__vector__attention_hyper_connection_post_fp32           = nn_amd_rocm_base__vector__attention_hyper_connection_post_fp32;
    nn->nn__matrix__attention_hyper_connection_post                = nn_amd_rocm_base__matrix__attention_hyper_connection_post;
    nn->nn__matrix__attention_hyper_connection_post_fp32           = nn_amd_rocm_base__matrix__attention_hyper_connection_post_fp32;
    nn->nn__vector__attention_index_select              = nn_amd_rocm_base__vector__attention_index_select;
    nn->nn__vector__attention_kimi_delta_step                  = nn_amd_rocm_base__vector__attention_kimi_delta_step;
    nn->nn__matrix__attention_kimi_delta_step_decayed         = nn_amd_rocm_base__matrix__attention_kimi_delta_step_decayed;
    nn->nn__vector__attention_absorb          = nn_amd_rocm_base__vector__attention_absorb;
    nn->nn__matrix__attention_absorb     = nn_amd_rocm_base__matrix__attention_absorb;
    nn->nn__vector__attention_expand          = nn_amd_rocm_base__vector__attention_expand;
    nn->nn__matrix__attention_expand     = nn_amd_rocm_base__matrix__attention_expand;
    nn->nn__vector__attention_index_scores              = nn_amd_rocm_base__vector__attention_index_scores;
    nn->nn__matrix__attention_index_scores         = nn_amd_rocm_base__matrix__attention_index_scores;
    nn->nn__matrix__attention_index_select         = nn_amd_rocm_base__matrix__attention_index_select;
    nn->nn__convolution__step_rows         = nn_amd_rocm_base__convolution__step_rows;
    nn->nn__matrix__attention_index_gather         = nn_amd_rocm_base__matrix__attention_index_gather;
    nn->nn__matrix__attention_score = nn_amd_rocm_base__matrix__attention_score;
    nn->nn__matrix__attention_mix        = nn_amd_rocm_base__matrix__attention_mix;
    nn->nn__matrix__attention_window_scores   = nn_amd_rocm_base__matrix__attention_window_scores;
    nn->nn__matrix__attention_window_mix      = nn_amd_rocm_base__matrix__attention_window_mix;
    nn->nn__matrix__attention_weights    = nn_amd_rocm_base__matrix__attention_weights;
    nn->nn__matrix__attention_residual_mix = nn_amd_rocm_base__matrix__attention_residual_mix;
    nn->nn__matrix__attention_weights_tq = nn_amd_rocm_base__matrix__attention_weights_tq;
    nn->nn__matrix__attention_residual_mix_tq = nn_amd_rocm_base__matrix__attention_residual_mix_tq;
    nn->nn__vector__attention_states          = nn_amd_rocm_base__vector__attention_states;
    nn->nn__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16 = nn_amd_rocm_base__matrix__matrix_multiply_fast_int8_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16 = nn_amd_rocm_base__matrix__matrix_multiply_fast_int8_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_fast_int8_tq8                    = nn_amd_rocm_base__expert__rows_sum_fast_int8_tq8;
    nn->nn__expert__rows_sum_fast_int8_tq4                    = nn_amd_rocm_base__expert__rows_sum_fast_int8_tq4;
    nn->nn__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16             = nn_amd_rocm_base__vector__matrix_multiply_vector_fast_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16     = nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_fast_int8_tq_tqfp16_fp16;
    nn->nn__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16 = nn_amd_rocm_base__vector__matrix_multiply_vector_grouped_sum_fast_int8_tq_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_fp16_fp16_fp16 = nn_amd_rocm_base__matrix__matrix_multiply_fast_fp16_fp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_tq8_tqfp16_fp16 = nn_amd_rocm_base__matrix__matrix_multiply_fast_tq8_tqfp16_fp16;
    nn->nn__matrix__matrix_multiply_fast_tq4_tqfp16_fp16 = nn_amd_rocm_base__matrix__matrix_multiply_fast_tq4_tqfp16_fp16;
    nn->nn__expert__rows_sum_fast_tq8                    = nn_amd_rocm_base__expert__rows_sum_fast_tq8;
    nn->nn__expert__rows_sum_fast_tq4                    = nn_amd_rocm_base__expert__rows_sum_fast_tq4;
    nn->nn__expert__rows_sum_grouped_fast_tq             = nn_amd_rocm_base__expert__rows_sum_grouped_fast_tq;
    nn->nn__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16 = nn_amd_rocm_base__matrix__matrix_multiply_grouped_pairs_fast_tq_tqfp16_fp16;
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_DOORS_CUH */
