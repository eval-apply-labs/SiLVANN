;; ERNIE 5.5's PROMPT AS ROWS, DEFUNS OVER nn's WORDS. Read after ernie5_words.lisp where the boot asks for both
;; (▶ ernie5.py `words`, `rows`), and it redefines `layer_rows`: a layer once over a chunk's positions, every product a
;; matrix times the chunk's rows in one launch. The arithmetic is a position's (▶ ernie5_words.lisp), a row a position.
;;
;;   over the rows at once   a site's collapse, norm and turn; every map; the norms; the rotary turns, a row its own
;;                           angles; the activation; the routers' choice into the chunk's handed inputs; the streams' mix after
;;   a row at a time         what reads the caches: a row's key laid in the ring and its group, then its scores, weights
;;                           and mix over what the positions before it left there — a row attends its own past, and the
;;                           ring's rows are written as the chunk passes
;;
;; The chunk's buffers (r_…) hold ROWS rows; a chunk of fewer uses their first rows, each matrix made over them for the
;; chunk's count.

(defun (rows_fp16 buffer row_count columns) (nn__matrix__create_fp16 buffer row_count columns))
(defun (rows_turned buffer row_count columns) (nn__matrix__create_tqfp16 buffer row_count columns))
(defun (halves buffer start count) (nn__vector__view buffer start count nn__vector__datatype__fp16))
;; the rotary tails of `row_count` rows of heads: from the first head's tail to the last row's last
(defun (rows_tails buffer row_count row_stride heads head_stride)
  (nn__vector__view buffer (- head_stride ROPE) (+ (* (- row_count 1) row_stride) (+ (* (- heads 1) head_stride) ROPE))
                    nn__vector__datatype__fp16))

;; ── a site over the chunk ──────────────────────────────────────────────────────────────────────────────────────────────
;; every row's streams collapsed by its own mix (a record a row in `mix`), normed into r_input, turned into r_turned
(defun (site_input_rows map base scale norm mix row_count)
  (begin (nn__matrix__attention_hyper_connection_pre_fp32 streams_rows map base scale r_collapsed mix HIDDEN STREAMS
                                                          MIX_ITERATIONS EPSILON MIX_EPSILON row_count)
         (nn__matrix__rmsnorm (nn__matrix__create_fp32 r_collapsed row_count HIDDEN) norm EPSILON
                              (rows_fp16 r_input row_count HIDDEN))
         (nn__matrix__convert_fp16_tqfp16 (rows_fp16 r_input row_count HIDDEN) (rows_turned r_turned row_count HIDDEN))))

(defun (site_answer_rows answer mix row_count)
  (nn__matrix__attention_hyper_connection_post_fp32 streams_rows answer mix streams_rows HIDDEN STREAMS row_count))

;; ── compressed attention over the chunk, from r_turned into r_y ────────────────────────────────────────────────────────
(defun (compressed_rows l first row_count)
  (let ((row 0) (group 0) (attend 0)
        (query_width (* HEADS HEAD_WIDTH)) (output_width (* GROUPS OUTPUT_RANK))
        (angles (nn__vector__view ANGLES (* first ROPE) (* row_count ROPE) nn__vector__datatype__fp32)))
    ;; every row's rank, latent, queries and output gate
    (nn__matrix__matrix_multiply (nth W_QUERY_DOWN l) (rows_turned r_turned row_count HIDDEN) (rows_fp16 r_q_down row_count QUERY_RANK))
    (nn__matrix__matrix_multiply (nth W_KEY_VALUE l) (rows_turned r_turned row_count HIDDEN)
                                 (rows_fp16 r_key_value row_count HEAD_WIDTH))
    (nn__matrix__rmsnorm (rows_fp16 r_q_down row_count QUERY_RANK) (nth W_QUERY_NORM l) EPSILON
                         (rows_fp16 r_rank row_count QUERY_RANK))
    (nn__matrix__convert_fp16_tqfp16 (rows_fp16 r_rank row_count QUERY_RANK) (rows_turned r_rank_turned row_count QUERY_RANK))
    (nn__matrix__matrix_multiply (nth W_QUERY_UP l) (rows_turned r_rank_turned row_count QUERY_RANK)
                                 (rows_fp16 r_q_up row_count query_width))
    (nn__matrix__matrix_multiply (nth W_OUTPUT_GATE l) (rows_turned r_rank_turned row_count QUERY_RANK)
                                 (rows_fp16 r_o_gate row_count output_width))
    ;; every head of every row normed by its own size, its tail turned by its row's angles; the latents the same
    (nn__matrix__rmsnorm (rows_fp16 r_q_up (* row_count HEADS) HEAD_WIDTH) ones EPSILON
                         (rows_fp16 r_query (* row_count HEADS) HEAD_WIDTH))
    (nn__matrix__rotate_adjacent_pairs (rows_tails r_query row_count query_width HEADS HEAD_WIDTH) angles
                                       (rows_tails r_query row_count query_width HEADS HEAD_WIDTH)
                                       row_count HEADS query_width HEAD_WIDTH ROPE 0)
    (nn__matrix__rmsnorm (rows_fp16 r_key_value row_count HEAD_WIDTH) (nth W_KEY_VALUE_NORM l) EPSILON
                         (rows_fp16 r_key_value row_count HEAD_WIDTH))
    (nn__matrix__rotate_adjacent_pairs (rows_tails r_key_value row_count HEAD_WIDTH 1 HEAD_WIDTH) angles
                                       (rows_tails r_key_value row_count HEAD_WIDTH 1 HEAD_WIDTH)
                                       row_count 1 HEAD_WIDTH HEAD_WIDTH ROPE 0)
    (nn__matrix__matrix_multiply (nth W_COMPRESSOR_KEY_VALUE l) (rows_turned r_turned row_count HIDDEN)
                                 (rows_fp16 r_pool_key_value row_count HEAD_WIDTH))
    (nn__matrix__matrix_multiply (nth W_COMPRESSOR_GATE l) (rows_turned r_turned row_count HIDDEN)
                                 (rows_fp16 r_pool_gate row_count HEAD_WIDTH))
    ;; a row at a time: its latent into the ring, its place in its group, then its heads over the caches and their mix
    (while '(< row row_count)
           '(begin (nn__vector__copy (halves r_key_value (* row HEAD_WIDTH) HEAD_WIDTH)
                                     (ring_row l (ring_place (+ first row))))
                   (group_row l (+ first row) (halves r_pool_key_value (* row HEAD_WIDTH) HEAD_WIDTH)
                              (halves r_pool_gate (* row HEAD_WIDTH) HEAD_WIDTH))
                   (set! attend (+ (if (< (+ first row) WINDOW) (+ (+ first row) 1) WINDOW) (pooled_by (+ first row))))
                   (nn__vector__attention_score (halves r_query (* row query_width) query_width) (nth W_CACHE l) scores
                                                HEADS 1 HEAD_WIDTH 0 attend)
                   (nn__vector__attention_softmax_sink scores (nth W_SINK l) HEADS attend)
                   (nn__vector__attention_mix scores (nth W_CACHE l) (halves r_attended (* row query_width) query_width)
                                              HEADS 1 HEAD_WIDTH 0 attend)
                   (nn__vector__attention_mix (nth W_HEAD_MIX l) (halves r_attended (* row query_width) query_width)
                                              (halves r_mixed (* row query_width) query_width) HEADS 1 HEAD_WIDTH 0 HEADS)
                   (set! row (+ row 1))))
    (nn__matrix__rotate_adjacent_pairs (rows_tails r_mixed row_count query_width HEADS HEAD_WIDTH) angles
                                       (rows_tails r_mixed row_count query_width HEADS HEAD_WIDTH)
                                       row_count HEADS query_width HEAD_WIDTH ROPE 1)
    ;; the output, low-rank in groups: a row's groups are rows of their own here, gathered a group together, each group
    ;; through its own matrix, its answers put back in their rows' places
    (nn__matrix__convert_fp16_tqfp16 (rows_fp16 r_mixed (* row_count GROUPS) GROUP_WIDTH)
                                     (rows_turned r_mixed_turned (* row_count GROUPS) GROUP_WIDTH))
    (nn__matrix__row_reorder (rows_turned r_mixed_turned (* row_count GROUPS) GROUP_WIDTH)
                             (nn__vector__view order_groups 0 (* row_count GROUPS))
                             (rows_turned r_groups_together (* ROWS GROUPS) GROUP_WIDTH))
    (while '(< group GROUPS)
           '(begin (nn__matrix__matrix_multiply
                     (nth (nth W_OUTPUT_GROUPS l) group)
                     (rows_turned (nn__vector__view r_groups_together (* (* group ROWS) GROUP_WIDTH) (* row_count GROUP_WIDTH)
                                                    nn__vector__datatype__tqfp16)
                                  row_count GROUP_WIDTH)
                     (rows_fp16 r_group_answer row_count OUTPUT_RANK))
                   (nn__matrix__row_replace (rows_fp16 r_group_answer row_count OUTPUT_RANK)
                                            (nn__vector__view order_back (* group ROWS) row_count)
                                            (rows_fp16 r_grouped (* row_count GROUPS) OUTPUT_RANK))
                   (set! group (+ group 1))))
    (nn__vector__sigmoid (halves r_o_gate 0 (* row_count output_width)) (halves r_o_gate 0 (* row_count output_width)))
    (nn__vector__pointwise_multiply (halves r_grouped 0 (* row_count output_width)) (halves r_o_gate 0 (* row_count output_width))
                                    (halves r_grouped 0 (* row_count output_width)))
    (nn__matrix__convert_fp16_tqfp16 (rows_fp16 r_grouped row_count output_width) (rows_turned r_grouped_turned row_count output_width))
    (nn__matrix__matrix_multiply (nth W_OUTPUT l) (rows_turned r_grouped_turned row_count output_width)
                                 (rows_fp16 r_y row_count HIDDEN))))

;; ── sparse attention over the chunk, from r_turned into r_y ────────────────────────────────────────────────────────────
(defun (sparse_rows l first row_count)
  (let ((row 0) (attend 0)
        (query_width (* SPARSE_HEADS (+ SPARSE_PLAIN ROPE))) (plain_width (* SPARSE_HEADS SPARSE_PLAIN))
        (rope_width (* SPARSE_HEADS ROPE)) (key_width (+ SPARSE_LATENT ROPE)) (value_width (* SPARSE_HEADS SPARSE_VALUE))
        (latents (* SPARSE_HEADS SPARSE_LATENT))
        (angles (nn__vector__view ANGLES_SPARSE (* first ROPE) (* row_count ROPE) nn__vector__datatype__fp32))
        (chunk_keys (nn__vector__view (nth W_ROPE_KEYS l) (* first ROPE) (* row_count ROPE) nn__vector__datatype__fp16)))
    (nn__matrix__matrix_multiply (nth W_QUERY_DOWN l) (rows_turned r_turned row_count HIDDEN) (rows_fp16 r_q_down row_count QUERY_RANK))
    (nn__matrix__matrix_multiply (nth W_KEY_VALUE l) (rows_turned r_turned row_count HIDDEN)
                                 (rows_fp16 r_key_value row_count key_width))
    (nn__matrix__rmsnorm (rows_fp16 r_q_down row_count QUERY_RANK) (nth W_QUERY_NORM l) EPSILON
                         (rows_fp16 r_rank row_count QUERY_RANK))
    (nn__matrix__convert_fp16_tqfp16 (rows_fp16 r_rank row_count QUERY_RANK) (rows_turned r_rank_turned row_count QUERY_RANK))
    (nn__matrix__matrix_multiply (nth W_QUERY_UP l) (rows_turned r_rank_turned row_count QUERY_RANK)
                                 (rows_fp16 r_q_up row_count query_width))
    (nn__matrix__matrix_multiply (nth W_OUTPUT_GATE l) (rows_turned r_rank_turned row_count QUERY_RANK)
                                 (rows_fp16 r_o_gate row_count value_width))
    ;; the chunk's rows of the cache — each latent normed — and of the rotary keys, turned; the queries' rotary parts turned
    (nn__matrix__rmsnorm (rows_fp16 r_key_value row_count key_width) (nth W_KEY_VALUE_NORM l) EPSILON
                         (rows_fp16 (nn__vector__view (nth W_CACHE l) (* first SPARSE_LATENT) (* row_count SPARSE_LATENT)
                                                      nn__vector__datatype__fp16)
                                    row_count SPARSE_LATENT))
    (nn__matrix__copy_rows (halves r_key_value SPARSE_LATENT (+ (* (- row_count 1) key_width) ROPE)) key_width chunk_keys ROPE
                           ROPE row_count)
    (nn__matrix__rotate_adjacent_pairs chunk_keys angles chunk_keys row_count 1 ROPE ROPE ROPE 0)
    (nn__matrix__rotate_adjacent_pairs (halves r_q_up plain_width (+ (* (- row_count 1) query_width) rope_width)) angles
                                       (halves r_q_up plain_width (+ (* (- row_count 1) query_width) rope_width))
                                       row_count SPARSE_HEADS query_width ROPE ROPE 0)
    ;; every row's plain queries together, absorbed into the latent
    (nn__matrix__copy_rows r_q_up query_width r_plain plain_width plain_width row_count)
    (nn__matrix__attention_absorb r_plain (nth W_EXPAND l) r_absorbed SPARSE_HEADS SPARSE_PLAIN SPARSE_LATENT
                                  (+ SPARSE_PLAIN SPARSE_VALUE) ABSORB_SCALE row_count)
    ;; a row at a time: its heads over every position to its own, the latent's scores plus the rotary ones
    (while '(< row row_count)
           '(begin (set! attend (+ (+ first row) 1))
                   (nn__vector__attention_score (halves r_absorbed (* row latents) latents) (nth W_CACHE l) scores
                                                SPARSE_HEADS 1 SPARSE_LATENT 0 attend)
                   (nn__vector__attention_score (halves r_q_up (+ (* row query_width) plain_width) rope_width) (nth W_ROPE_KEYS l)
                                                scores_rope SPARSE_HEADS 1 ROPE 0 attend)
                   (nn__vector__add (nn__vector__view scores 0 (* SPARSE_HEADS attend) nn__vector__datatype__fp32)
                                    (nn__vector__view scores_rope 0 (* SPARSE_HEADS attend) nn__vector__datatype__fp32)
                                    (nn__vector__view scores 0 (* SPARSE_HEADS attend) nn__vector__datatype__fp32))
                   (nn__vector__attention_softmax_sink scores (nth W_SINK l) SPARSE_HEADS attend)
                   (nn__vector__attention_mix scores (nth W_CACHE l) (halves r_attended (* row latents) latents)
                                              SPARSE_HEADS 1 SPARSE_LATENT 0 attend)
                   (set! row (+ row 1))))
    (nn__matrix__attention_expand r_attended (nth W_EXPAND l) r_expanded SPARSE_HEADS SPARSE_VALUE SPARSE_LATENT
                                  (+ SPARSE_PLAIN SPARSE_VALUE) SPARSE_PLAIN row_count)
    (set! row 0)
    (while '(< row row_count)
           '(begin (nn__vector__attention_mix (nth W_HEAD_MIX l) (halves r_expanded (* row value_width) value_width)
                                              (halves r_mixed (* row value_width) value_width)
                                              SPARSE_HEADS 1 SPARSE_VALUE 0 SPARSE_HEADS)
                   (set! row (+ row 1))))
    (nn__vector__sigmoid (halves r_o_gate 0 (* row_count value_width)) (halves r_o_gate 0 (* row_count value_width)))
    (nn__vector__pointwise_multiply (halves r_mixed 0 (* row_count value_width)) (halves r_o_gate 0 (* row_count value_width))
                                    (halves r_mixed 0 (* row_count value_width)))
    (nn__matrix__convert_fp16_tqfp16 (rows_fp16 r_mixed row_count value_width) (rows_turned r_mixed_turned row_count value_width))
    (nn__matrix__matrix_multiply (nth W_OUTPUT l) (rows_turned r_mixed_turned row_count value_width)
                                 (rows_fp16 r_y row_count HIDDEN))))

;; ── the experts' site over the chunk ───────────────────────────────────────────────────────────────────────────────────
;; the gated MLP on r_turned into `out`, a buffer of the chunk's rows: every row's gates, then every row's ups
(defun (gated_rows l out row_count)
  (let ((inner (nth W_INNER l)))
    (nn__matrix__matrix_multiply (nth W_SHARED_GATE l) (rows_turned r_turned row_count HIDDEN) (rows_fp16 r_gate_up row_count inner))
    (nn__matrix__matrix_multiply (nth W_SHARED_UP l) (rows_turned r_turned row_count HIDDEN)
                                 (rows_fp16 (halves r_gate_up (* row_count inner) (* row_count inner)) row_count inner))
    (nn__vector__softcap_silu_multiply (halves r_gate_up 0 (* 2 (* row_count inner))) GATE_CAP UP_CAP
                                       (halves r_activated 0 (* row_count inner)))
    (nn__matrix__convert_fp16_tqfp16 (rows_fp16 r_activated row_count inner) (rows_turned r_activated_turned row_count inner))
    (nn__matrix__matrix_multiply (nth W_SHARED_DOWN l) (rows_turned r_activated_turned row_count inner)
                                 (rows_fp16 out row_count HIDDEN))))

;; every row's shared answer kept, and its handed input: the latent turned at the row's start, the weights and the picks the
;; routers' choice writes after it
(defun (before_experts_rows l row_count)
  (begin (site_input_rows (nth W_EXPERTS_MAP l) (nth W_EXPERTS_BASE l) (nth W_EXPERTS_SCALE l) (nth W_EXPERTS_NORM l)
                          experts_mix_rows row_count)
         (gated_rows l shared_rows row_count)
         (nn__matrix__matrix_multiply (nth W_LATENT_IN l) (rows_turned r_turned row_count HIDDEN) (rows_fp16 r_latent row_count LATENT))
         (nn__matrix__convert_fp16_tqfp16 (rows_fp16 r_latent row_count LATENT) (rows_turned r_latent_turned row_count LATENT))
         (nn__matrix__copy_rows r_latent_turned LATENT handed_inputs HANDED_INPUT_HALVES LATENT row_count)
         (nn__matrix__matrix_multiply (nth W_ROUTERS l) (rows_fp16 r_input row_count HIDDEN)
                                      (rows_fp16 r_logits row_count (* 2 EXPERTS)))
         (nn__matrix__top_k_scored_pair (rows_fp16 r_logits row_count (* 2 EXPERTS)) TOP_K handed_inputs HANDED_INPUT_PICKS_AT LATENT_BYTES
                                        HANDED_INPUT_ROW (nth W_ROUTER_BIAS l) (nth W_ROUTER_FACTOR l) 1)))

(defun (after_experts_rows l row_count)
  (begin (nn__matrix__rmsnorm (rows_fp16 routed_rows row_count LATENT) (nth W_LATENT_NORM l) EPSILON
                              (rows_fp16 r_normed row_count LATENT))
         (nn__matrix__convert_fp16_tqfp16 (rows_fp16 r_normed row_count LATENT) (rows_turned r_normed_turned row_count LATENT))
         (nn__matrix__matrix_multiply (nth W_LATENT_OUT l) (rows_turned r_normed_turned row_count LATENT)
                                      (rows_fp16 r_y row_count HIDDEN))
         (nn__vector__add (halves r_y 0 (* row_count HIDDEN)) (nn__vector__view shared_rows 0 (* row_count HIDDEN))
                          (halves r_y 0 (* row_count HIDDEN)))
         (site_answer_rows r_y experts_mix_rows row_count)))

(defun (layer_rows_words layer_number from_position row_count)
  (begin (site_input_rows (nth W_ATTENTION_MAP layer_number) (nth W_ATTENTION_BASE layer_number)
                          (nth W_ATTENTION_SCALE layer_number) (nth W_ATTENTION_NORM layer_number) attention_mix_rows row_count)
         (if (eq? (nth W_SPARSE layer_number) 1)
             (sparse_rows layer_number from_position row_count)
             (compressed_rows layer_number from_position row_count))
         (site_answer_rows r_y attention_mix_rows row_count)
         (if (eq? (nth ROUTED layer_number) 1)
             (begin (before_experts_rows layer_number row_count)
                    (experts_rows layer_number row_count)
                    (after_experts_rows layer_number row_count))
             (begin (site_input_rows (nth W_EXPERTS_MAP layer_number) (nth W_EXPERTS_BASE layer_number)
                                     (nth W_EXPERTS_SCALE layer_number) (nth W_EXPERTS_NORM layer_number) experts_mix_rows
                                     row_count)
                    (gated_rows layer_number r_y row_count)
                    (site_answer_rows r_y experts_mix_rows row_count)))))

;; a sparse layer whose context runs its indexer (INDEXED) is the package's verbs': the language has no words for the
;; indexer's choice
(defun (layer_rows layer_number from_position row_count)
  (if (if INDEXED (eq? (nth W_SPARSE layer_number) 1) (< 1 0))
      (package_layer_rows layer_number from_position row_count)
      (layer_rows_words layer_number from_position row_count)))