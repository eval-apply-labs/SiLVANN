;; QWEN 3.5 OVER SEVERAL CARDS — TENSOR PARALLEL (NN-87). Read after qwen3_5.lisp when the boot asks for it, and it
;; redefines `layers` and `rows`: a dense model's every layer is split over CARDS cards — each holds its share of every
;; layer's heads and of its MLP's width, and the same columns of the projection back — so each card's mixer and MLP is a
;; partial sum, and the verbs, given the group as their last argument, add the cards' partials over the cards' own memory
;; and hand every card the whole (▶ nn's contracts/objects/partials.cuh). The embedding and the head stay card 0's: card 0
;; embeds, and the group's reduce of its rows with every other card's zeros is every card's residual.
;; An MoE (NN-99 ①, ROUTED, its experts on the CPU): its mixers split as a dense model's; its MoE block — the norm, the
;; router, the CPU's experts, the shared expert onto the residual — card 0's whole, and the layer's answer every card's
;; the same way as the embedding, card 0's with every other card's zeros.
;; With a tier on every card (NN-99 ②, CARD_TIER): every card runs the router, and a position's picks are shared out
;; among the cards that hold them, the rest the CPU's (▶ nn's `nn__expert_tier__visit_group`); card 0 adds the CPU's sum
;; and the shared expert to its own, every other card hands in its experts' sum, and the group's reduce is the layer's
;; answer. A prompt's rows go through card 0's tier and the CPU, the other cards' zeros.
;; The model's shared expert (NN-99 ③) is one more member of the position's picks: the visit gives it to the card with the
;; fewest and says so in the picks' cell past them (TOP_K) — that card's post_expert adds it, the others' none.
;;
;; What the boot binds besides qwen3_5.lisp's (▶ qwen3_5.py `_bindings`):
;;   CARDS GROUP          how many cards, and their group's number
;;   TP_POS               a node array: the position, set by card 0 before it hands the others their token — a
;;                        prompt chunk's first position, and TP_N its rows
;;   TP_I                 a node array, a cell a card: the layer a card's closure form is at — a closure form writes no
;;                        binding
;;   TOP_K                the router's picks: the cell past them says which card adds the shared expert
;;   X_OF H_OF ZERO_OF CS_OF MIXER_OF MLP_OF XS_OF H1S_OF MIXER_ROWS_OF MLP_ROWS_OF
;;                        a card's own buffers and tables, an array indexed by its worker: a closure form names them
;;                        through
;;                        (sys__worker__id), as it cannot call a procedure


;; ── after a layer's mixer, on card 0: a dense model's MLP part, or an MoE's block, whole, and its answer handed round ─
(if ROUTED
    (if CARD_TIER
        (defun (mlp_tp i)
          (begin (ai_qwen_3__pre_expert h (nth PRE i) handed_input picks)
                 ;; the visit first, so the CPU runs beside the cards' experts (▶ qwen3_5.lisp ⑤)
                 (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER i) routed_k nn__expert_tier 1)
                 (sys__node_array__set HERE 0 i)
                 (let ((expert_sum (sys__scheduler__add CPU names xq_ready)))     ; answered as the CPU's c_routed
                   (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER i) routed_k nn__expert_tier)
                   (nn__buffer__copy (sys__answer__wait expert_sum) routed HIDDEN_BYTES))
                 (nn__vector__add routed routed_k routed HIDDEN)
                 (if (eq? (nth picks TOP_K) 1)
                     (ai_qwen_3__post_expert h handed_input routed (nth POST i) x)
                     (nn__vector__add h routed x HIDDEN))
                 (nn__vector__partials_reduce GROUP x x HIDDEN)))
        (defun (mlp_tp i)
          (begin (ai_qwen_3__pre_expert h (nth PRE i) handed_input picks)
                 (sys__node_array__set HERE 0 i)
                 (let ((expert_sum (sys__scheduler__add CPU names xq)))
                   (nn__buffer__copy (sys__answer__wait expert_sum) routed HIDDEN_BYTES))
                 (ai_qwen_3__post_expert h handed_input routed (nth POST i) x)
                 (nn__vector__partials_reduce GROUP x x HIDDEN))))
    (defun (mlp_tp i) (nn__vector__mlp h (nth MLP i) x h GROUP)))

(if ROUTED
    (if CARD_TIER
        (defun (mlp_rows_tp i n)
          (begin (ai_qwen_3__pre_expert_rows h1s (nth PRE i) handed_inputs n)
                 (nn__expert_tier__note handed_inputs nn__expert_tier (nth LAYER i) n HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT
                                        nn__expert_major__vram_promotion_threshold_picks)
                 (sys__node_array__set HERE 0 i) (sys__node_array__set nrows 0 n)
                 (let ((expert_sums (sys__scheduler__add CPU names xr)))          ; answered as the CPU's c_rrows
                   (ai_qwen_3__experts_rows handed_inputs (nth EXPERTS_TIER_ROWS i) rrows_k n nn__expert_tier)
                   (while '(eq? (sys__answer__ready expert_sums) (< 1 0)) '(< 0 1))
                   (nn__buffer__copy (sys__answer__wait expert_sums) rrows ROWS_BYTES))
                 (nn__vector__add rrows rrows_k rrows ROWS_HALVES)
                 (ai_qwen_3__post_expert_rows h1s handed_inputs rrows (nth POST i) xs n)
                 (nn__vector__partials_reduce GROUP xs xs (* n HIDDEN))))
        (defun (mlp_rows_tp i n)
          (begin (ai_qwen_3__pre_expert_rows h1s (nth PRE i) handed_inputs n)
                 (sys__node_array__set HERE 0 i) (sys__node_array__set nrows 0 n)
                 (let ((expert_sums (sys__scheduler__add CPU names xr)))
                   (while '(eq? (sys__answer__ready expert_sums) (< 1 0)) '(< 0 1))
                   (nn__buffer__copy (sys__answer__wait expert_sums) rrows ROWS_BYTES))
                 (ai_qwen_3__post_expert_rows h1s handed_inputs rrows (nth POST i) xs n)
                 (nn__vector__partials_reduce GROUP xs xs (* n HIDDEN)))))
    (defun (mlp_rows_tp i n) (nn__matrix__mlp h1s (nth MLP_ROWS i) xs n GROUP)))

;; ── card 0: its layers, the others handed theirs first and collected last ───────────────────────────────────────────
(if TIERED
    (defun (mixer_tp i pos into)
      (if (nth DELTANET i)
          (ai_qwen_3__deltanet x (nth MIXER i) into x GROUP)
          (ai_qwen_3__attention_tiered x (nth MIXER i) pos into x GROUP)))
    (defun (mixer_tp i pos into)
      (if (nth DELTANET i)
          (ai_qwen_3__deltanet x (nth MIXER i) into x GROUP)
          (ai_qwen_3__attention x (nth MIXER i) pos into x GROUP))))

(defun (layers pos)
  (let ((i 0) (s 1))
    (sys__node_array__set TP_POS 0 pos)
    (while '(< s CARDS) '(begin (sys__node_array__set TP_ASKED s (sys__scheduler__add s tp_names tp_card)) (set! s (+ s 1))))
    (nn__vector__partials_reduce GROUP x x HIDDEN)
    (while '(< i RUN) '(begin (mixer_tp i pos h) (mlp_tp i) (set! i (+ i 1))))
    (set! s 1)
    (while '(< s CARDS) '(begin (sys__answer__wait (nth TP_ASKED s)) (set! s (+ s 1))))
    (sys__release_defer__release_queue)                ; a token's deferred holds, card 0's (▶ sys's `sys__release_defer`)
    (type x)))


;; ── every other card: its angles, its residual from card 0, its layers — one closure form, the same for each card ────
(closure_form tp_card
  (begin
    (nn__vector__rope_angles (nth CS_OF (sys__worker__id)) (nth TP_POS 0) THETA ROTARY)
    (nn__vector__partials_reduce GROUP (nth ZERO_OF (sys__worker__id)) (nth X_OF (sys__worker__id)) HIDDEN)
    (sys__node_array__set TP_I (sys__worker__id) 0)
    (while '(< (nth TP_I (sys__worker__id)) RUN)
           '(begin
              (if (nth DELTANET (nth TP_I (sys__worker__id)))
                  (ai_qwen_3__deltanet (nth X_OF (sys__worker__id)) (nth (nth MIXER_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                       (nth H_OF (sys__worker__id)) (nth X_OF (sys__worker__id)) GROUP)
                  (if TIERED
                      (ai_qwen_3__attention_tiered (nth X_OF (sys__worker__id)) (nth (nth MIXER_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                                   (nth TP_POS 0) (nth H_OF (sys__worker__id)) (nth X_OF (sys__worker__id)) GROUP)
                      (ai_qwen_3__attention (nth X_OF (sys__worker__id)) (nth (nth MIXER_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                            (nth TP_POS 0) (nth H_OF (sys__worker__id)) (nth X_OF (sys__worker__id)) GROUP)))
              (if ROUTED                     ; an MoE's block card 0's: zeros, or this card's experts — and the answer
                  (if CARD_TIER
                      (begin
                        (ai_qwen_3__pre_expert (nth H_OF (sys__worker__id)) (nth (nth PRE_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                               (nth HANDED_INPUT_OF (sys__worker__id)) (nth PICKS_OF (sys__worker__id)))
                        (ai_qwen_3__experts (nth HANDED_INPUT_OF (sys__worker__id)) (nth PICKS_OF (sys__worker__id))
                                            (nth (nth EXPERTS_TIER_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                            (nth ROUTED_K_OF (sys__worker__id)) nn__expert_tier)
                        (if (eq? (nth (nth PICKS_OF (sys__worker__id)) TOP_K) 1)
                            (begin
                              (ai_qwen_3__post_expert (nth ZERO_OF (sys__worker__id)) (nth HANDED_INPUT_OF (sys__worker__id))
                                                      (nth ROUTED_K_OF (sys__worker__id))
                                                      (nth (nth POST_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                                      (nth X_OF (sys__worker__id)))
                              (nn__vector__partials_reduce GROUP (nth X_OF (sys__worker__id)) (nth X_OF (sys__worker__id)) HIDDEN))
                            (nn__vector__partials_reduce GROUP (nth ROUTED_K_OF (sys__worker__id)) (nth X_OF (sys__worker__id)) HIDDEN)))
                      (nn__vector__partials_reduce GROUP (nth ZERO_OF (sys__worker__id)) (nth X_OF (sys__worker__id)) HIDDEN))
                  (nn__vector__mlp (nth H_OF (sys__worker__id)) (nth (nth MLP_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                  (nth X_OF (sys__worker__id)) (nth H_OF (sys__worker__id)) GROUP))
              (sys__node_array__set TP_I (sys__worker__id) (+ (nth TP_I (sys__worker__id)) 1))))
    (sys__release_defer__release_queue)                ; this card's deferred holds, a token's or a chunk's (▶ sys's `sys__release_defer`)
    (type x)))

;; ── a prompt's chunk as rows: card 0 embeds them, hands every other card its rows, and runs its own ────────────────────
;; ⛳ a chunk's rows are at most the hot ring of a tiered cache (▶ qwen3_5.py `prefill`), as on one card
(defun (mixer_rows_tp i first n)
  (if (nth DELTANET i)
      (ai_qwen_3__deltanet_rows xs (nth MIXER_ROWS i) h1s n GROUP)
      (if TIERED
          (ai_qwen_3__attention_tiered_rows xs (nth MIXER_ROWS i) first h1s n GROUP)
          (ai_qwen_3__attention_rows xs (nth MIXER_ROWS i) first h1s n GROUP))))

;; a prompt's chunk over the group — llm_base's `decode_rows`, whose `rows` releases the chunk's deferred holds after it,
;; as `position` releases a token's after `decode` (▶ lisp/llm_base.lisp)
(defun (decode_rows first n)
  (let ((i 0) (s 1))
    (sys__node_array__set TP_POS 0 first)
    (sys__node_array__set TP_N 0 n)
    (while '(< s CARDS) '(begin (sys__node_array__set TP_ASKED s (sys__scheduler__add s tp_names tp_rows_card)) (set! s (+ s 1))))
    (nn__vector__partials_reduce GROUP xs xs (* n HIDDEN))
    (while '(< i RUN) '(begin (mixer_rows_tp i first n) (mlp_rows_tp i n) (set! i (+ i 1))))
    (set! s 1)
    (while '(< s CARDS) '(begin (sys__answer__wait (nth TP_ASKED s)) (set! s (+ s 1))))
    (sys__release_defer__release_queue)                ; a chunk's deferred holds, card 0's
    (type xs)))

;; every other card: zeros where card 0 has the chunk's embeddings, the group's reduce of them its rows, then its layers
(closure_form tp_rows_card
  (begin
    (nn__vector__zero (nth XS_OF (sys__worker__id)))
    (nn__vector__partials_reduce GROUP (nth XS_OF (sys__worker__id)) (nth XS_OF (sys__worker__id)) (* (nth TP_N 0) HIDDEN))
    (sys__node_array__set TP_I (sys__worker__id) 0)
    (while '(< (nth TP_I (sys__worker__id)) RUN)
           '(begin
              (if (nth DELTANET (nth TP_I (sys__worker__id)))
                  (ai_qwen_3__deltanet_rows (nth XS_OF (sys__worker__id)) (nth (nth MIXER_ROWS_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                            (nth H1S_OF (sys__worker__id)) (nth TP_N 0) GROUP)
                  (if TIERED
                      (ai_qwen_3__attention_tiered_rows (nth XS_OF (sys__worker__id)) (nth (nth MIXER_ROWS_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                                        (nth TP_POS 0) (nth H1S_OF (sys__worker__id)) (nth TP_N 0) GROUP)
                      (ai_qwen_3__attention_rows (nth XS_OF (sys__worker__id)) (nth (nth MIXER_ROWS_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                                 (nth TP_POS 0) (nth H1S_OF (sys__worker__id)) (nth TP_N 0) GROUP)))
              (if ROUTED
                  (begin (nn__vector__zero (nth XS_OF (sys__worker__id)))
                         (nn__vector__partials_reduce GROUP (nth XS_OF (sys__worker__id)) (nth XS_OF (sys__worker__id)) (* (nth TP_N 0) HIDDEN)))
                  (nn__matrix__mlp (nth H1S_OF (sys__worker__id)) (nth (nth MLP_ROWS_OF (sys__worker__id)) (nth TP_I (sys__worker__id)))
                                 (nth XS_OF (sys__worker__id)) (nth TP_N 0) GROUP))
              (sys__node_array__set TP_I (sys__worker__id) (+ (nth TP_I (sys__worker__id)) 1))))
    (sys__release_defer__release_queue)                ; this card's deferred holds, a token's or a chunk's (▶ sys's `sys__release_defer`)
    (type x)))

;; what a card's closure form sees: the closure starter bindings, the bindings as they stand
(closure_starter_bindings tp_names)
