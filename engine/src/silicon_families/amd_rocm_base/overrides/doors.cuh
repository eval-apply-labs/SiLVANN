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

/* Into nn's table, once, when the family is first asked for it. */
static inline void amd_rocm_base__override_doors(nn__doors* doors) {
    doors->turboquant_gemv      = amd_rocm_base__override_turboquant_gemv;
    doors->turboquant_gemv_int8 = amd_rocm_base__override_turboquant_gemv_int8;
    doors->hadamard_blocks              = amd_rocm_base__override_hadamard_blocks;
    doors->attention_weights            = amd_rocm_base__override_attention_weights;
    doors->attention_residual_mix       = amd_rocm_base__override_attention_residual_mix;
    doors->attention_scores             = amd_rocm_base__override_attention_scores;
    doors->attention_mix                = amd_rocm_base__override_attention_mix;
    doors->attention_causal_mix         = amd_rocm_base__override_attention_causal_mix;
    doors->attention_causal_scores_grouped = amd_rocm_base__override_attention_causal_scores_grouped;
    doors->attention_scores_grouped     = amd_rocm_base__override_attention_scores_grouped;
    doors->deltanet_steps               = amd_rocm_base__override_deltanet_steps;
    doors->deltanet_steps_gate          = amd_rocm_base__override_deltanet_steps_gate;
    doors->deltanet_step                = amd_rocm_base__override_deltanet_step;
    doors->deltanet_gates_rows          = amd_rocm_base__override_deltanet_gates_rows;
    doors->hadamard_rotate      = amd_rocm_base__override_hadamard_rotate;
    doors->turboquant_gemv_groups     = amd_rocm_base__override_gemv_groups;
    doors->turboquant_gemv_groups_n   = amd_rocm_base__override_gemv_groups_n;
    doors->turboquant_gemv_groups_sum = amd_rocm_base__override_gemv_groups_sum;
    doors->expert_rows          = amd_rocm_base__override_expert_rows;
    doors->expert_multiply_fp16 = amd_rocm_base__override_expert_multiply_fp16;
    doors->expert_rows_sum      = amd_rocm_base__override_expert_rows_sum;
    doors->expert_groups        = amd_rocm_base__override_expert_groups;
    doors->rmsnorm              = amd_rocm_base__override_rmsnorm;
    doors->rmsnorm_rows         = amd_rocm_base__override_rmsnorm_rows;
    doors->rmsnorm_rotate       = amd_rocm_base__override_rmsnorm_rotate;
    doors->rmsnorm_pair_rotate  = amd_rocm_base__override_rmsnorm_pair_rotate;
    doors->rmsnorm_fp32         = amd_rocm_base__override_rmsnorm_fp32;
    doors->rmsnorm_fp32_rows    = amd_rocm_base__override_rmsnorm_fp32_rows;
    doors->gated_rank           = amd_rocm_base__override_gated_rank;
    doors->gated_mean           = amd_rocm_base__override_gated_mean;
    doors->argmax               = amd_rocm_base__override_argmax;
    doors->vector_top_k         = amd_rocm_base__override_vector_top_k;
    doors->vector_penalize      = amd_rocm_base__override_vector_penalize;
    doors->vector_top_k_scored  = amd_rocm_base__override_vector_top_k_scored;
    doors->vector_top_k_biased  = amd_rocm_base__override_vector_top_k_biased;
    doors->vector_gate_tanh_rank = amd_rocm_base__override_vector_gate_tanh_rank;
    doors->vector_sum           = amd_rocm_base__override_vector_sum;
    doors->attention_merge      = amd_rocm_base__override_attention_merge;
    doors->attention_weights_tq      = amd_rocm_base__override_attention_weights_tq;
    doors->attention_residual_mix_tq = amd_rocm_base__override_attention_residual_mix_tq;
    doors->attention_set             = amd_rocm_base__override_attention_set;
    doors->attention_limits          = amd_rocm_base__override_attention_limits;
    doors->hadamard_ladder_rows      = amd_rocm_base__override_hadamard_ladder_rows;
    doors->hyper_logits              = amd_rocm_base__override_hyper_logits;
    doors->hyper_logits_fp32         = amd_rocm_base__override_hyper_logits_fp32;
    doors->hyper_pre                 = amd_rocm_base__override_hyper_pre;
    doors->hyper_pre_fp32            = amd_rocm_base__override_hyper_pre_fp32;
    doors->index_select              = amd_rocm_base__override_index_select;
    doors->kda_step                  = amd_rocm_base__override_kda_step;
    doors->kda_steps_decayed         = amd_rocm_base__override_kda_steps_decayed;
    doors->attention_absorb          = amd_rocm_base__override_attention_absorb;
    doors->attention_absorb_rows     = amd_rocm_base__override_attention_absorb_rows;
    doors->attention_expand          = amd_rocm_base__override_attention_expand;
    doors->attention_expand_rows     = amd_rocm_base__override_attention_expand_rows;
    doors->index_scores              = amd_rocm_base__override_index_scores;
    doors->index_scores_rows         = amd_rocm_base__override_index_scores_rows;
    doors->index_select_rows         = amd_rocm_base__override_index_select_rows;
    doors->convolution_steps         = amd_rocm_base__override_convolution_steps;
    doors->index_gather_rows         = amd_rocm_base__override_index_gather_rows;
    doors->attention_scores_grouped_rows = amd_rocm_base__override_attention_scores_grouped_rows;
    doors->attention_mix_rows        = amd_rocm_base__override_attention_mix_rows;
    doors->attention_window_scores   = amd_rocm_base__override_attention_window_scores;
    doors->attention_window_mix      = amd_rocm_base__override_attention_window_mix;
    doors->attention_weights_rows    = amd_rocm_base__override_attention_weights_rows;
    doors->attention_residual_mix_rows = amd_rocm_base__override_attention_residual_mix_rows;
    doors->attention_weights_tq_rows = amd_rocm_base__override_attention_weights_tq_rows;
    doors->attention_residual_mix_tq_rows = amd_rocm_base__override_attention_residual_mix_tq_rows;
    doors->attention_states          = amd_rocm_base__override_attention_states;
}

#endif /* SILVANN__SILICON_FAMILIES_AMD_ROCM_BASE_OVERRIDES_DOORS_CUH */
