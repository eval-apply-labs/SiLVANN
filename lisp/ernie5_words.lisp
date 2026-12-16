;; ERNIE 5.5's LAYER AND HEAD AS DEFUNS OVER nn's WORDS. Read after ernie5.lisp when the boot asks for it (▶ ernie5.py
;; `words`), and it redefines `layer` and `logits`: every step one of nn's words over the objects `_words` binds — a
;; layer's matrices and small records, an array a kind indexed by the layer's place (W_…), and the vectors a position's
;; steps write (w_…). The arithmetic is the package's layer verbs', step for step (▶ its cpu/opcodes/layer__abi.cuh).
;;
;;   a site          the streams collapsed by the site's own mix and normed (`site_input`), the site's answer mixed back
;;                   into the streams by that mix (nn's hyper-connection words)
;;   compressed      one latent a position: the window's ring and a pooled latent a RATIO positions after it
;;   sparse          a latent and a rotary key a position, every position attended
;;   the experts     the shared expert, the latent's handed input and the two routers' choice; then their sum back

;; ── a position's places in a compressed layer's caches ─────────────────────────────────────────────────────────────────
;; its row of the ring, its place in its group, its group, and the pooled latents it attends: the groups complete by it
(defun (ring_place pos) (remainder pos WINDOW))
(defun (group_place pos) (remainder pos RATIO))
(defun (group_of pos) (quotient pos RATIO))
(defun (pooled_by pos) (quotient (+ pos 1) RATIO))

;; ── a site: its input, and its answer back into the streams ────────────────────────────────────────────────────────────
;; the streams collapsed by the mix made from `map`, `base` and `scale` (kept in `mix`), normed into w_input, turned into
;; the pack's basis in w_turned
(defun (site_input map base scale norm mix)
  (begin (nn__vector__attention_hyper_connection_pre_fp32 streams map base scale w_collapsed mix HIDDEN STREAMS
                                                          MIX_ITERATIONS EPSILON MIX_EPSILON)
         (nn__vector__rmsnorm w_collapsed norm EPSILON w_input)
         (nn__vector__convert_fp16_tqfp16 w_input w_turned)))

(defun (site_answer answer mix)
  (nn__vector__attention_hyper_connection_post_fp32 streams answer mix streams HIDDEN STREAMS))

;; a part of a vector, typed as its vector is
(defun (part vector start count) (nn__vector__view vector start count))

;; ── compressed attention at `pos`, from w_turned into w_y ──────────────────────────────────────────────────────────────
(defun (ring_row l row) (nn__vector__view (nth W_CACHE l) (* row HEAD_WIDTH) HEAD_WIDTH nn__vector__datatype__fp16))
(defun (turn_of pos) (nn__vector__view ANGLES (* pos ROPE) ROPE nn__vector__datatype__fp32))
;; the rotary part of every head of `heads_vector`, a head `stride` on: its last ROPE halves
(defun (rotary_tails heads_vector heads stride)
  (nn__vector__view heads_vector (- stride ROPE) (+ (* (- heads 1) stride) ROPE)))

;; a position's place in its group filled; the group complete, it is pooled, normed, its tail turned at the group's first
;; position, and laid after the ring
(defun (group_row l pos key_value gate)
  (begin (nn__vector__copy key_value
                           (nn__vector__view (nth W_GROUP l) (* (group_place pos) HEAD_WIDTH) HEAD_WIDTH nn__vector__datatype__fp16))
         (nn__vector__copy gate
                           (nn__vector__view (nth W_GROUP l) (* (+ RATIO (group_place pos)) HEAD_WIDTH) HEAD_WIDTH
                                             nn__vector__datatype__fp16))
         (if (eq? (+ (group_place pos) 1) RATIO)
             (begin (nn__vector__attention_index_pool
                      (nth W_GROUP l)
                      (nn__vector__view (nth W_GROUP l) (* RATIO HEAD_WIDTH) (* RATIO HEAD_WIDTH) nn__vector__datatype__fp16)
                      (nth W_COMPRESSOR_PLACES l) w_pooled 1 HEAD_WIDTH RATIO)
                    (nn__vector__rmsnorm w_pooled (nth W_COMPRESSOR_NORM l) EPSILON (ring_row l (+ WINDOW (group_of pos))))
                    (nn__vector__rotate_adjacent_pairs (rotary_tails (ring_row l (+ WINDOW (group_of pos))) 1 HEAD_WIDTH)
                                                       (turn_of (- (+ pos 1) RATIO))
                                                       (rotary_tails (ring_row l (+ WINDOW (group_of pos))) 1 HEAD_WIDTH)
                                                       HEAD_WIDTH ROPE 0))
             0)))

(defun (compressor l pos)
  (begin (nn__vector__matrix_multiply_vector (nth W_COMPRESSOR_KEY_VALUE l) w_turned w_pool_key_value)
         (nn__vector__matrix_multiply_vector (nth W_COMPRESSOR_GATE l) w_turned w_pool_gate)
         (group_row l pos w_pool_key_value w_pool_gate)))

(defun (compressed l pos)
  (let ((attend (+ (if (< pos WINDOW) (+ pos 1) WINDOW) (pooled_by pos))) (group 0))
    ;; the query's rank and the position's latent; every head's query and the output gate's logits from the rank
    (nn__vector__matrix_multiply_vector (nth W_QUERY_DOWN l) w_turned w_q_down)
    (nn__vector__matrix_multiply_vector (nth W_KEY_VALUE l) w_turned w_key_value)
    (nn__vector__rmsnorm w_q_down (nth W_QUERY_NORM l) EPSILON w_rank)
    (nn__vector__convert_fp16_tqfp16 w_rank w_rank_turned)
    (nn__vector__matrix_multiply_vector (nth W_QUERY_UP l) w_rank_turned w_q_up)
    (nn__vector__matrix_multiply_vector (nth W_OUTPUT_GATE l) w_rank_turned w_o_gate)
    (nn__matrix__rmsnorm w_q_up_heads ones EPSILON w_query_heads)
    ;; the position's row of the ring: its latent normed, its tail turned; the queries' tails turned
    (nn__vector__rmsnorm w_key_value (nth W_KEY_VALUE_NORM l) EPSILON (ring_row l (ring_place pos)))
    (nn__vector__rotate_adjacent_pairs (rotary_tails (ring_row l (ring_place pos)) 1 HEAD_WIDTH) (turn_of pos)
                                       (rotary_tails (ring_row l (ring_place pos)) 1 HEAD_WIDTH) HEAD_WIDTH ROPE 0)
    (nn__vector__rotate_adjacent_pairs (rotary_tails w_query HEADS HEAD_WIDTH) (turn_of pos)
                                       (rotary_tails w_query HEADS HEAD_WIDTH) HEAD_WIDTH ROPE 0)
    (compressor l pos)
    ;; every head over the ring's rows and the pooled latents after them, with its sink; the heads mixed; tails back
    (nn__vector__attention_score w_query (nth W_CACHE l) scores HEADS 1 HEAD_WIDTH 0 attend)
    (nn__vector__attention_softmax_sink scores (nth W_SINK l) HEADS attend)
    (nn__vector__attention_mix scores (nth W_CACHE l) w_attended HEADS 1 HEAD_WIDTH 0 attend)
    (nn__vector__attention_mix (nth W_HEAD_MIX l) w_attended w_mixed HEADS 1 HEAD_WIDTH 0 HEADS)
    (nn__vector__rotate_adjacent_pairs (rotary_tails w_mixed HEADS HEAD_WIDTH) (turn_of pos)
                                       (rotary_tails w_mixed HEADS HEAD_WIDTH) HEAD_WIDTH ROPE 1)
    ;; the output, low-rank in groups: each group's heads through its own rows; gated; the output's second map
    (nn__vector__convert_fp16_tqfp16 w_mixed w_mixed_turned)
    (while '(< group GROUPS)
           '(begin (nn__vector__matrix_multiply_vector (nth (nth W_OUTPUT_GROUPS l) group)
                                                       (part w_mixed_turned (* group GROUP_WIDTH) GROUP_WIDTH)
                                                       (part w_grouped (* group OUTPUT_RANK) OUTPUT_RANK))
                   (set! group (+ group 1))))
    (nn__vector__sigmoid w_o_gate w_o_gate)
    (nn__vector__pointwise_multiply w_grouped w_o_gate w_grouped)
    (nn__vector__convert_fp16_tqfp16 w_grouped w_grouped_turned)
    (nn__vector__matrix_multiply_vector (nth W_OUTPUT l) w_grouped_turned w_y)))

;; ── sparse attention at `pos`, from w_turned into w_y ──────────────────────────────────────────────────────────────────
(defun (sparse l pos)
  (let ((attend (+ pos 1)) (query_rope (part w_q_up_sparse (* SPARSE_HEADS SPARSE_PLAIN) (* SPARSE_HEADS ROPE))))
    (nn__vector__matrix_multiply_vector (nth W_QUERY_DOWN l) w_turned w_q_down)
    (nn__vector__matrix_multiply_vector (nth W_KEY_VALUE l) w_turned w_key_value_sparse)
    (nn__vector__rmsnorm w_q_down (nth W_QUERY_NORM l) EPSILON w_rank)
    (nn__vector__convert_fp16_tqfp16 w_rank w_rank_turned)
    (nn__vector__matrix_multiply_vector (nth W_QUERY_UP l) w_rank_turned w_q_up_sparse)
    (nn__vector__matrix_multiply_vector (nth W_OUTPUT_GATE l) w_rank_turned w_o_gate_sparse)
    ;; the position's row of the cache — its latent normed — and its rotary key turned; the queries' rotary parts turned
    (nn__vector__rmsnorm (part w_key_value_sparse 0 SPARSE_LATENT) (nth W_KEY_VALUE_NORM l) EPSILON
                         (nn__vector__view (nth W_CACHE l) (* pos SPARSE_LATENT) SPARSE_LATENT nn__vector__datatype__fp16))
    (nn__vector__rotate_adjacent_pairs (part w_key_value_sparse SPARSE_LATENT ROPE)
                                       (nn__vector__view ANGLES_SPARSE (* pos ROPE) ROPE nn__vector__datatype__fp32)
                                       (nn__vector__view (nth W_ROPE_KEYS l) (* pos ROPE) ROPE nn__vector__datatype__fp16)
                                       ROPE ROPE 0)
    (nn__vector__rotate_adjacent_pairs query_rope (nn__vector__view ANGLES_SPARSE (* pos ROPE) ROPE nn__vector__datatype__fp32)
                                       query_rope ROPE ROPE 0)
    ;; a head's plain query absorbed into the latent through its key rows; its scores over the cache plus the rotary ones
    (nn__vector__attention_absorb w_q_up_sparse (nth W_EXPAND l) w_absorbed SPARSE_HEADS SPARSE_PLAIN SPARSE_LATENT
                                  (+ SPARSE_PLAIN SPARSE_VALUE) ABSORB_SCALE)
    (nn__vector__attention_score w_absorbed (nth W_CACHE l) scores SPARSE_HEADS 1 SPARSE_LATENT 0 attend)
    (nn__vector__attention_score query_rope (nth W_ROPE_KEYS l) scores_rope SPARSE_HEADS 1 ROPE 0 attend)
    (nn__vector__add (nn__vector__view scores 0 (* SPARSE_HEADS attend) nn__vector__datatype__fp32)
                     (nn__vector__view scores_rope 0 (* SPARSE_HEADS attend) nn__vector__datatype__fp32)
                     (nn__vector__view scores 0 (* SPARSE_HEADS attend) nn__vector__datatype__fp32))
    (nn__vector__attention_softmax_sink scores (nth W_SINK l) SPARSE_HEADS attend)
    ;; a latent a head, through the head's value rows; the heads mixed; gated; the output's map
    (nn__vector__attention_mix scores (nth W_CACHE l) w_attended_sparse SPARSE_HEADS 1 SPARSE_LATENT 0 attend)
    (nn__vector__attention_expand w_attended_sparse (nth W_EXPAND l) w_expanded SPARSE_HEADS SPARSE_VALUE SPARSE_LATENT
                                  (+ SPARSE_PLAIN SPARSE_VALUE) SPARSE_PLAIN)
    (nn__vector__attention_mix (nth W_HEAD_MIX l) w_expanded w_mixed_sparse SPARSE_HEADS 1 SPARSE_VALUE 0 SPARSE_HEADS)
    (nn__vector__sigmoid w_o_gate_sparse w_o_gate_sparse)
    (nn__vector__pointwise_multiply w_mixed_sparse w_o_gate_sparse w_mixed_sparse)
    (nn__vector__convert_fp16_tqfp16 w_mixed_sparse w_mixed_sparse_turned)
    (nn__vector__matrix_multiply_vector (nth W_OUTPUT l) w_mixed_sparse_turned w_y)))

;; ── the two sites ──────────────────────────────────────────────────────────────────────────────────────────────────────
(defun (attention_site l pos)
  (begin (site_input (nth W_ATTENTION_MAP l) (nth W_ATTENTION_BASE l) (nth W_ATTENTION_SCALE l) (nth W_ATTENTION_NORM l)
                     attention_mix)
         (if (eq? (nth W_SPARSE l) 1) (sparse l pos) (compressed l pos))
         (site_answer w_y attention_mix)))

;; the gated MLP on w_turned — the shared expert, a dense layer's MLP — into `out`: the activation soft-capped
(defun (gated l out)
  (let ((inner (nth W_INNER l)))
    (nn__vector__matrix_multiply_vector (nth W_SHARED_GATE l) w_turned (part w_gate_up 0 inner))
    (nn__vector__matrix_multiply_vector (nth W_SHARED_UP l) w_turned (part w_gate_up inner inner))
    (nn__vector__softcap_silu_multiply (part w_gate_up 0 (+ inner inner)) GATE_CAP UP_CAP (part w_activated 0 inner))
    (nn__vector__convert_fp16_tqfp16 (part w_activated 0 inner) (part w_activated_turned 0 inner))
    (nn__vector__matrix_multiply_vector (nth W_SHARED_DOWN l) (part w_activated_turned 0 inner) out)))

;; the experts' site up to its experts: the shared expert's answer kept, the handed input — the input through the latent's map,
;; turned, then the weights — and the two routers' choice in `picks`
(defun (before_experts l)
  (begin (site_input (nth W_EXPERTS_MAP l) (nth W_EXPERTS_BASE l) (nth W_EXPERTS_SCALE l) (nth W_EXPERTS_NORM l) experts_mix)
         (gated l shared)
         (nn__vector__matrix_multiply_vector (nth W_LATENT_IN l) w_turned w_latent)
         (nn__vector__convert_fp16_tqfp16 w_latent (nn__vector__view handed_input 0 LATENT nn__vector__datatype__tqfp16))
         (nn__vector__matrix_multiply_vector (nth W_ROUTERS l) w_input w_logits)
         (nn__vector__top_k_scored_pair w_logits TOP_K picks (nn__vector__view handed_input LATENT 16 nn__vector__datatype__fp16)
                                        (nth W_ROUTER_BIAS l) (nth W_ROUTER_FACTOR l) 1)))

;; the experts' sum normed, through the latent's map back to the model's width, plus the shared expert's answer
(defun (after_experts l)
  (begin (nn__vector__rmsnorm routed (nth W_LATENT_NORM l) EPSILON w_normed)
         (nn__vector__convert_fp16_tqfp16 w_normed w_normed_turned)
         (nn__vector__matrix_multiply_vector (nth W_LATENT_OUT l) w_normed_turned w_y)
         (nn__vector__add w_y shared w_y)
         (site_answer w_y experts_mix)))

(defun (layer_words layer_number pos)
  (begin (attention_site layer_number pos)
         (if (eq? (nth ROUTED layer_number) 1)
             (begin (before_experts layer_number)
                    (experts layer_number)
                    (after_experts layer_number))
             (begin (site_input (nth W_EXPERTS_MAP layer_number) (nth W_EXPERTS_BASE layer_number)
                                (nth W_EXPERTS_SCALE layer_number) (nth W_EXPERTS_NORM layer_number) experts_mix)
                    (gated layer_number w_y)
                    (site_answer w_y experts_mix)))))

;; a sparse layer whose context runs its indexer (INDEXED) is the package's verbs': the language has no words for the
;; indexer's choice
(defun (layer layer_number pos)
  (if (if INDEXED (eq? (nth W_SPARSE layer_number) 1) (< 1 0))
      (package_layer layer_number pos)
      (layer_words layer_number pos)))

;; ── the head ───────────────────────────────────────────────────────────────────────────────────────────────────────────
(defun (logits)
  (begin (site_input head_map head_base head_scale W_HEAD_NORM attention_mix)
         (nn__vector__matrix_multiply_vector W_VOCABULARY w_turned logits_h)
         (nn__vector__multimax logits_h head_knees logits_h)))
