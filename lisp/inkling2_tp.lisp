;; INKLING 2 OVER SEVERAL CARDS — TENSOR PARALLEL. Read after inkling2.lisp when the boot asks for it (`tensor_parallel`),
;; and it redefines `position` and `rows`, the two the host calls; a group's application and its runs are procedures of
;; their own names here, inkling2.lisp's one-card ones left as they are.
;;
;; ⛳ A CARD HOLDS ITS SHARE OF EVERY LAYER'S HEADS AND ITS SHARE OF THE EXPERTS (⚖ 2026-11-27, the experts split across
;; the cards): each card holds its query heads' rows of the attention's products and the key and value heads they read —
;; their cache, their short convolutions — and its heads' columns of the output's matrix, so its attention's answer is a
;; partial sum, which the verb, handed the group as its last argument, adds over the cards (▶ nn's
;; contracts/objects/partials.cuh). Every card also holds the experts numbered its own (its experts table's range), so
;; a position's sum over its picks is the cards' partial sums added the same way. What reads the whole stream — the
;; learned mixes, the message gates, the norms, the router, the convolutions of the attention's answer and of the
;; experts' sum — every card runs whole on the same values, so each card's stream is the same to the bit, and a pick is
;; the same pick on every card. The embedding and the head are card 0's: card 0 embeds, and the group's reduce of its
;; row with every other card's stream zeroed is every card's stream.
;;
;; What the boot binds besides inkling2.lisp's (▶ inkling2.py `_card_bindings`):
;;   CARDS GROUP          how many cards, and their group's number
;;   APPLICATIONS         a position's applications of a layer, 48
;;   TP_LAYER TP_MESSAGES the layer an application is of, and 1 where it is told what the pass before saw
;;   TP_STEP              what comes before an application: 1 the loop's start kept, 2 a pass's end handed on and the
;;                        loop's start again, 0 nothing
;;   TP_POS               a node array: the position and its place in a sliding layer's ring, set by card 0 before it hands
;;                        the others their closure form — a prompt chunk's first position, and TP_N its rows
;;   TP_A TP_R            node arrays, a cell a card: the application a card's closure form is at, and a chunk's row —
;;                        a closure form writes no binding
;;   STREAM_OF LOOP_START_OF STATES_OF PASS_STATES_OF ONES_OF HANDED_INPUT_OF PICKS_OF ROUTED_OF WORK_OF LAYER_TABLES_OF
;;   APPLICATION_TABLES_OF EXPERTS_CARD_OF STREAM_ROWS_OF LOOP_START_ROWS_OF STATES_ROWS_OF PASS_STATES_ROWS_OF HANDED_INPUTS_OF
;;   ROUTED_ROWS_OF WORK_ROWS_OF
;;                        a card's own buffers and tables, an array indexed by its worker: a closure form names them
;;                        through
;;                        (sys__worker__id), as it cannot call a procedure


;; ── card 0: its share of the experts, the cards' sums added; an application with the group ─────────────────────────
(defun (experts_group layer_number)
  (begin (ai_thinkingmachines__inkling_2__experts handed_input picks (nth EXPERTS_CARD layer_number) routed)
         (nn__vector__partials_reduce GROUP routed routed HIDDEN)))

(defun (layer_group layer_number application with_messages pos ring_row)
  (begin (ai_thinkingmachines__inkling_2__before_experts (nth LAYER_TABLES layer_number) (nth APPLICATION_TABLES application)
                                                         WORK with_messages pos ring_row picks GROUP)
         (experts_group layer_number)
         (ai_thinkingmachines__inkling_2__after_experts (nth LAYER_TABLES layer_number) (nth APPLICATION_TABLES application)
                                                        WORK routed)))

;; layers `from` up to `to`, the first's application `application`, no messages — inkling2.lisp's `run`, the group's
(defun (run_group from to application pos ring_row)
  (let ((layer_number from))
    (while '(< layer_number to)
           '(begin (layer_group layer_number (+ application (- layer_number from)) 0 pos ring_row)
                   (set! layer_number (+ layer_number 1))))
    (type stream)))

;; a second or third pass — inkling2.lisp's `pass`, the group's
(defun (pass_group application pos ring_row)
  (begin (pass_end)
         (nn__vector__copy loop_start stream)
         (let ((layer_number LOOP_FROM))
           (while '(< layer_number LOOP_TO)
                  '(begin (layer_group layer_number (+ application (- layer_number LOOP_FROM)) 1 pos ring_row)
                          (set! layer_number (+ layer_number 1)))))
         (type stream)))

;; a position: every other card handed its closure form first, card 0's embedding every card's, card 0's layers, the
;; others' waited for last
(defun (position tok pos)
  (let ((ring_row (ring pos)) (card 1))
    (sys__node_array__set TP_POS 0 pos)
    (sys__node_array__set TP_POS 1 ring_row)
    (while '(< card CARDS) '(begin (sys__node_array__set TP_ASKED card (sys__scheduler__add card tp_names tp_card))
                                   (set! card (+ card 1))))
    (embed tok)
    (nn__vector__partials_reduce GROUP stream stream HIDDEN)
    (run_group 0 LOOP_FROM 0 pos ring_row)
    (nn__vector__copy stream loop_start)
    (run_group LOOP_FROM LOOP_TO LOOP_FROM pos ring_row)
    (pass_group (+ LOOP_FROM (- LOOP_TO LOOP_FROM)) pos ring_row)
    (pass_group (+ LOOP_FROM (* 2 (- LOOP_TO LOOP_FROM))) pos ring_row)
    (run_group LOOP_TO LAYERS (+ LOOP_FROM (* 3 (- LOOP_TO LOOP_FROM))) pos ring_row)
    (set! card 1)
    (while '(< card CARDS) '(begin (sys__answer__wait (nth TP_ASKED card)) (set! card (+ card 1))))
    (sys__release_defer__release_queue)                ; a token's deferred holds, card 0's (▶ sys's `sys__release_defer`)
    (type stream)))


;; ── every other card: its stream from card 0's embedding, then the applications in turn — one closure form, the same
;;    for each card ───────────────────────────────────────────────────────────────────────────────────────────────────────
(closure_form tp_card
  (begin
    (nn__vector__zero (nth STREAM_OF (sys__worker__id)))
    (nn__vector__partials_reduce GROUP (nth STREAM_OF (sys__worker__id)) (nth STREAM_OF (sys__worker__id)) HIDDEN)
    (sys__node_array__set TP_A (sys__worker__id) 0)
    (while '(< (nth TP_A (sys__worker__id)) APPLICATIONS)
           '(begin
              (if (eq? (nth TP_STEP (nth TP_A (sys__worker__id))) 1)
                  (nn__vector__copy (nth STREAM_OF (sys__worker__id)) (nth LOOP_START_OF (sys__worker__id)))
                  (if (eq? (nth TP_STEP (nth TP_A (sys__worker__id))) 2)
                      (begin
                        (nn__vector__copy (nn__vector__view (nth STATES_OF (sys__worker__id)) (* 2 HIDDEN) HIDDEN) (nn__vector__view (nth PASS_STATES_OF (sys__worker__id)) 0 HIDDEN))
                        (nn__vector__rmsnorm (nn__vector__view (nth STREAM_OF (sys__worker__id)) 0 HIDDEN nn__vector__datatype__fp16) (nn__vector__view (nth ONES_OF (sys__worker__id)) 0 HIDDEN nn__vector__datatype__fp16) EPSILON (nn__vector__view (nn__vector__view (nth PASS_STATES_OF (sys__worker__id)) HIDDEN HIDDEN) 0 HIDDEN nn__vector__datatype__fp16))
                        (nn__vector__copy (nth LOOP_START_OF (sys__worker__id)) (nth STREAM_OF (sys__worker__id))))
                      0))
              (ai_thinkingmachines__inkling_2__before_experts
                (nth (nth LAYER_TABLES_OF (sys__worker__id)) (nth TP_LAYER (nth TP_A (sys__worker__id))))
                (nth (nth APPLICATION_TABLES_OF (sys__worker__id)) (nth TP_A (sys__worker__id))) (nth WORK_OF (sys__worker__id))
                (nth TP_MESSAGES (nth TP_A (sys__worker__id))) (nth TP_POS 0) (nth TP_POS 1) (nth PICKS_OF (sys__worker__id)) GROUP)
              (ai_thinkingmachines__inkling_2__experts
                (nth HANDED_INPUT_OF (sys__worker__id)) (nth PICKS_OF (sys__worker__id))
                (nth (nth EXPERTS_CARD_OF (sys__worker__id)) (nth TP_LAYER (nth TP_A (sys__worker__id)))) (nth ROUTED_OF (sys__worker__id)))
              (nn__vector__partials_reduce GROUP (nth ROUTED_OF (sys__worker__id)) (nth ROUTED_OF (sys__worker__id)) HIDDEN)
              (ai_thinkingmachines__inkling_2__after_experts
                (nth (nth LAYER_TABLES_OF (sys__worker__id)) (nth TP_LAYER (nth TP_A (sys__worker__id))))
                (nth (nth APPLICATION_TABLES_OF (sys__worker__id)) (nth TP_A (sys__worker__id))) (nth WORK_OF (sys__worker__id))
                (nth ROUTED_OF (sys__worker__id)))
              (sys__node_array__set TP_A (sys__worker__id) (+ (nth TP_A (sys__worker__id)) 1))))
    (sys__release_defer__release_queue)                ; this card's deferred holds, a token's or a chunk's (▶ sys's `sys__release_defer`)
    (type stream)))


;; ── a prompt's chunk as rows: card 0 embeds them, every card's rows the group's reduce of them, then the applications
;;    over the chunk with the group ────────────────────────────────────────────────────────────────────────────────────
(defun (experts_rows_group layer_number row_count)
  (begin (ai_thinkingmachines__inkling_2__experts_rows handed_inputs row_count (nth EXPERTS_CARD layer_number) routed_rows)
         (nn__vector__partials_reduce GROUP routed_rows routed_rows (* row_count HIDDEN))))

(defun (layer_rows_group layer_number application with_messages from_position row_count)
  (begin (ai_thinkingmachines__inkling_2__before_experts_rows (nth LAYER_TABLES layer_number) (nth APPLICATION_TABLES application)
                                                              WORK_ROWS with_messages from_position row_count GROUP)
         (experts_rows_group layer_number row_count)
         (ai_thinkingmachines__inkling_2__after_experts_rows (nth LAYER_TABLES layer_number) (nth APPLICATION_TABLES application)
                                                             WORK_ROWS routed_rows row_count)))

(defun (run_rows_group from to application from_position row_count)
  (let ((layer_number from))
    (while '(< layer_number to)
           '(begin (layer_rows_group layer_number (+ application (- layer_number from)) 0 from_position row_count)
                   (set! layer_number (+ layer_number 1))))
    (type stream_rows)))

(defun (pass_rows_group application from_position row_count)
  (begin (pass_end_rows row_count)
         (nn__vector__copy loop_start_rows stream_rows)
         (let ((layer_number LOOP_FROM))
           (while '(< layer_number LOOP_TO)
                  '(begin (layer_rows_group layer_number (+ application (- layer_number LOOP_FROM)) 1 from_position row_count)
                          (set! layer_number (+ layer_number 1)))))
         (type stream_rows)))

(defun (rows from_position row_count)
  (let ((card 1))
    (sys__node_array__set TP_POS 0 from_position)
    (sys__node_array__set TP_N 0 row_count)
    (while '(< card CARDS) '(begin (sys__node_array__set TP_ASKED card (sys__scheduler__add card tp_names tp_rows_card))
                                   (set! card (+ card 1))))
    (embed_rows row_count)
    (nn__vector__partials_reduce GROUP stream_rows stream_rows (* row_count HIDDEN))
    (run_rows_group 0 LOOP_FROM 0 from_position row_count)
    (nn__vector__copy stream_rows loop_start_rows)
    (run_rows_group LOOP_FROM LOOP_TO LOOP_FROM from_position row_count)
    (pass_rows_group (+ LOOP_FROM (- LOOP_TO LOOP_FROM)) from_position row_count)
    (pass_rows_group (+ LOOP_FROM (* 2 (- LOOP_TO LOOP_FROM))) from_position row_count)
    (run_rows_group LOOP_TO LAYERS (+ LOOP_FROM (* 3 (- LOOP_TO LOOP_FROM))) from_position row_count)
    (nn__vector__copy (part stream_rows (- row_count 1) HIDDEN) stream)
    (nn__vector__copy (part states_rows (- row_count 1) STATES_HALVES) states)
    (set! card 1)
    (while '(< card CARDS) '(begin (sys__answer__wait (nth TP_ASKED card)) (set! card (+ card 1))))
    (sys__release_defer__release_queue)                ; a chunk's deferred holds, card 0's
    (type stream_rows)))

;; every other card: zeros where card 0 has the chunk's embeddings, the group's reduce of them its rows, then the
;; applications over the chunk in turn — a pass's end each row's, as `pass_end_rows`
(closure_form tp_rows_card
  (begin
    (nn__vector__zero (nth STREAM_ROWS_OF (sys__worker__id)))
    (nn__vector__partials_reduce GROUP (nth STREAM_ROWS_OF (sys__worker__id)) (nth STREAM_ROWS_OF (sys__worker__id)) (* (nth TP_N 0) HIDDEN))
    (sys__node_array__set TP_A (sys__worker__id) 0)
    (while '(< (nth TP_A (sys__worker__id)) APPLICATIONS)
           '(begin
              (if (eq? (nth TP_STEP (nth TP_A (sys__worker__id))) 1)
                  (nn__vector__copy (nth STREAM_ROWS_OF (sys__worker__id)) (nth LOOP_START_ROWS_OF (sys__worker__id)))
                  (if (eq? (nth TP_STEP (nth TP_A (sys__worker__id))) 2)
                      (begin
                        (sys__node_array__set TP_R (sys__worker__id) 0)
                        (while '(< (nth TP_R (sys__worker__id)) (nth TP_N 0))
                               '(begin
                                  (nn__vector__copy (nn__vector__view (nth STATES_ROWS_OF (sys__worker__id))
                                                                       (* (+ (* (nth TP_R (sys__worker__id)) STATES_ROWS) 2) HIDDEN) HIDDEN) (nn__vector__view (nth PASS_STATES_ROWS_OF (sys__worker__id))
                                                                       (* (* (nth TP_R (sys__worker__id)) 2) HIDDEN) HIDDEN))
                                  (nn__vector__rmsnorm (nn__vector__view (nn__vector__view (nth STREAM_ROWS_OF (sys__worker__id)) (* (nth TP_R (sys__worker__id)) HIDDEN) HIDDEN) 0 HIDDEN nn__vector__datatype__fp16) (nn__vector__view (nth ONES_OF (sys__worker__id)) 0 HIDDEN nn__vector__datatype__fp16) EPSILON (nn__vector__view (nn__vector__view (nth PASS_STATES_ROWS_OF (sys__worker__id))
                                                                         (* (+ (* (nth TP_R (sys__worker__id)) 2) 1) HIDDEN) HIDDEN) 0 HIDDEN nn__vector__datatype__fp16))
                                  (sys__node_array__set TP_R (sys__worker__id) (+ (nth TP_R (sys__worker__id)) 1))))
                        (nn__vector__copy (nth LOOP_START_ROWS_OF (sys__worker__id)) (nth STREAM_ROWS_OF (sys__worker__id))))
                      0))
              (ai_thinkingmachines__inkling_2__before_experts_rows
                (nth (nth LAYER_TABLES_OF (sys__worker__id)) (nth TP_LAYER (nth TP_A (sys__worker__id))))
                (nth (nth APPLICATION_TABLES_OF (sys__worker__id)) (nth TP_A (sys__worker__id))) (nth WORK_ROWS_OF (sys__worker__id))
                (nth TP_MESSAGES (nth TP_A (sys__worker__id))) (nth TP_POS 0) (nth TP_N 0) GROUP)
              (ai_thinkingmachines__inkling_2__experts_rows
                (nth HANDED_INPUTS_OF (sys__worker__id)) (nth TP_N 0)
                (nth (nth EXPERTS_CARD_OF (sys__worker__id)) (nth TP_LAYER (nth TP_A (sys__worker__id)))) (nth ROUTED_ROWS_OF (sys__worker__id)))
              (nn__vector__partials_reduce GROUP (nth ROUTED_ROWS_OF (sys__worker__id)) (nth ROUTED_ROWS_OF (sys__worker__id))
                                    (* (nth TP_N 0) HIDDEN))
              (ai_thinkingmachines__inkling_2__after_experts_rows
                (nth (nth LAYER_TABLES_OF (sys__worker__id)) (nth TP_LAYER (nth TP_A (sys__worker__id))))
                (nth (nth APPLICATION_TABLES_OF (sys__worker__id)) (nth TP_A (sys__worker__id))) (nth WORK_ROWS_OF (sys__worker__id))
                (nth ROUTED_ROWS_OF (sys__worker__id)) (nth TP_N 0))
              (sys__node_array__set TP_A (sys__worker__id) (+ (nth TP_A (sys__worker__id)) 1))))
    (sys__release_defer__release_queue)                ; this card's deferred holds, a token's or a chunk's (▶ sys's `sys__release_defer`)
    (type stream)))

;; ── a prompt read layer-major over the group (`stream`, ⚖ 2026-11-30 *"the setup is the same as the single card one as
;;    they were already split per card"*): a slice of chunks held on every card — each card's STREAM_S, HANDED_INPUTS_S,
;;    ROUTED_S … its own (▶ inkling2.py `_card_experts`) — and every application once over it, as one card's
;;    `rows_slice` (▶ inkling2.lisp): every chunk's verb before the experts, with the group; then the card's share of the
;;    layer's experts once over all the slice's rows — the card's own experts, no tier — the cards' sums added over the
;;    slice at once; then every chunk's verb after them. Card 0 embeds the slice (▶ inkling2.py `_prefill_streamed`),
;;    every card's streams the group's reduce of them, as `rows`'s are a chunk's. Every card calls the group's reduces in
;;    the same order, card 0 here and the others in `tp_slice_card`.
(if STREAM
    (begin
      (defun (slice_layer_group layer_number application with_messages first k last_n w)
        (let ((c 0) (n w) (all (+ (* (- k 1) w) last_n)))
          (while '(< c k)
                 '(begin (set! n (if (eq? c (- k 1)) last_n w))
                         (ai_thinkingmachines__inkling_2__before_experts_rows (nth LAYER_TABLES layer_number)
                                                                              (nth APPLICATION_TABLES application)
                                                                              (nth WORK_SLICE c) with_messages (+ first (* c w)) n
                                                                              GROUP)
                         (set! c (+ c 1))))
          (ai_thinkingmachines__inkling_2__experts_rows HANDED_INPUTS_S all (nth EXPERTS_SLICE layer_number) ROUTED_S)
          (nn__vector__partials_reduce GROUP ROUTED_S ROUTED_S (* all HIDDEN))
          (set! c 0)
          (while '(< c k)
                 '(begin (set! n (if (eq? c (- k 1)) last_n w))
                         (ai_thinkingmachines__inkling_2__after_experts_rows (nth LAYER_TABLES layer_number)
                                                                             (nth APPLICATION_TABLES application)
                                                                             (nth WORK_SLICE c) (part_rows ROUTED_S c n HIDDEN w) n)
                         (set! c (+ c 1))))
          (type STREAM_S)))
      (defun (run_slice_group from to application with_messages first k last_n w)
        (let ((layer_number from))
          (while '(< layer_number to)
                 '(begin (slice_layer_group layer_number (+ application (- layer_number from)) with_messages first k last_n w)
                         (set! layer_number (+ layer_number 1))))
          (type STREAM_S)))
      ;; a second or third pass over the slice — what the pass before leaves each row, then the loop's start again
      (defun (pass_slice_group application first k last_n w)
        (let ((row 0) (all (+ (* (- k 1) w) last_n)))
          (while '(< row all)
                 '(begin (nn__vector__copy (part STATES_S (+ (* row STATES_ROWS) 2) HIDDEN) (part PASS_STATES_S (* row 2) HIDDEN))
                         (nn__vector__rmsnorm (nn__vector__view (part STREAM_S row HIDDEN) 0 HIDDEN nn__vector__datatype__fp16) (nn__vector__view ones 0 HIDDEN nn__vector__datatype__fp16) EPSILON (nn__vector__view (part PASS_STATES_S (+ (* row 2) 1) HIDDEN) 0 HIDDEN nn__vector__datatype__fp16))
                         (set! row (+ row 1))))
          (nn__vector__copy LOOP_START_S STREAM_S)
          (run_slice_group LOOP_FROM LOOP_TO application 1 first k last_n w)))
      (defun (rows_slice first k last_n w)
        (let ((card 1) (all (+ (* (- k 1) w) last_n)))
          (sys__node_array__set TP_POS 0 first)
          (sys__node_array__set TP_SLICE 0 k)
          (sys__node_array__set TP_SLICE 1 last_n)
          (sys__node_array__set TP_SLICE 2 w)
          (sys__node_array__set TP_SLICE 3 all)
          (while '(< card CARDS) '(begin (sys__node_array__set TP_ASKED card (sys__scheduler__add card tp_names tp_slice_card))
                                         (set! card (+ card 1))))
          (nn__vector__partials_reduce GROUP STREAM_S STREAM_S (* all HIDDEN))
          (run_slice_group 0 LOOP_FROM 0 0 first k last_n w)
          (nn__vector__copy STREAM_S LOOP_START_S)
          (run_slice_group LOOP_FROM LOOP_TO LOOP_FROM 0 first k last_n w)
          (pass_slice_group (+ LOOP_FROM (- LOOP_TO LOOP_FROM)) first k last_n w)
          (pass_slice_group (+ LOOP_FROM (* 2 (- LOOP_TO LOOP_FROM))) first k last_n w)
          (run_slice_group LOOP_TO LAYERS (+ LOOP_FROM (* 3 (- LOOP_TO LOOP_FROM))) 0 first k last_n w)
          (nn__vector__copy (part STREAM_S (- all 1) HIDDEN) stream)
          (nn__vector__copy (part STATES_S (- all 1) STATES_HALVES) states)
          (set! card 1)
          (while '(< card CARDS) '(begin (sys__answer__wait (nth TP_ASKED card)) (set! card (+ card 1))))
          (type STREAM_S))))
    (< 0 1))

;; every other card: zeros where card 0 has the slice's embeddings, the group's reduce of them its streams, then every
;; application over the slice in turn — TP_SLICE its chunks, its last chunk's rows, a chunk's rows and all its rows; a
;; pass's end each row's, as `pass_slice_group`
(closure_form tp_slice_card
  (begin
    (nn__vector__zero (nth STREAM_S_OF (sys__worker__id)))
    (nn__vector__partials_reduce GROUP (nth STREAM_S_OF (sys__worker__id)) (nth STREAM_S_OF (sys__worker__id)) (* (nth TP_SLICE 3) HIDDEN))
    (sys__node_array__set TP_A (sys__worker__id) 0)
    (while '(< (nth TP_A (sys__worker__id)) APPLICATIONS)
           '(begin
              (if (eq? (nth TP_STEP (nth TP_A (sys__worker__id))) 1)
                  (nn__vector__copy (nth STREAM_S_OF (sys__worker__id)) (nth LOOP_START_S_OF (sys__worker__id)))
                  (if (eq? (nth TP_STEP (nth TP_A (sys__worker__id))) 2)
                      (begin
                        (sys__node_array__set TP_R (sys__worker__id) 0)
                        (while '(< (nth TP_R (sys__worker__id)) (nth TP_SLICE 3))
                               '(begin
                                  (nn__vector__copy (nn__vector__view (nth STATES_S_OF (sys__worker__id))
                                                                       (* (+ (* (nth TP_R (sys__worker__id)) STATES_ROWS) 2) HIDDEN) HIDDEN) (nn__vector__view (nth PASS_STATES_S_OF (sys__worker__id))
                                                                       (* (* (nth TP_R (sys__worker__id)) 2) HIDDEN) HIDDEN))
                                  (nn__vector__rmsnorm (nn__vector__view (nn__vector__view (nth STREAM_S_OF (sys__worker__id)) (* (nth TP_R (sys__worker__id)) HIDDEN) HIDDEN) 0 HIDDEN nn__vector__datatype__fp16) (nn__vector__view (nth ONES_OF (sys__worker__id)) 0 HIDDEN nn__vector__datatype__fp16) EPSILON (nn__vector__view (nn__vector__view (nth PASS_STATES_S_OF (sys__worker__id))
                                                                         (* (+ (* (nth TP_R (sys__worker__id)) 2) 1) HIDDEN) HIDDEN) 0 HIDDEN nn__vector__datatype__fp16))
                                  (sys__node_array__set TP_R (sys__worker__id) (+ (nth TP_R (sys__worker__id)) 1))))
                        (nn__vector__copy (nth LOOP_START_S_OF (sys__worker__id)) (nth STREAM_S_OF (sys__worker__id))))
                      0))
              (sys__node_array__set TP_C (sys__worker__id) 0)
              (while '(< (nth TP_C (sys__worker__id)) (nth TP_SLICE 0))
                     '(begin
                        (ai_thinkingmachines__inkling_2__before_experts_rows
                          (nth (nth LAYER_TABLES_OF (sys__worker__id)) (nth TP_LAYER (nth TP_A (sys__worker__id))))
                          (nth (nth APPLICATION_TABLES_OF (sys__worker__id)) (nth TP_A (sys__worker__id)))
                          (nth (nth WORK_SLICE_OF (sys__worker__id)) (nth TP_C (sys__worker__id)))
                          (nth TP_MESSAGES (nth TP_A (sys__worker__id)))
                          (+ (nth TP_POS 0) (* (nth TP_C (sys__worker__id)) (nth TP_SLICE 2)))
                          (if (eq? (nth TP_C (sys__worker__id)) (- (nth TP_SLICE 0) 1)) (nth TP_SLICE 1) (nth TP_SLICE 2))
                          GROUP)
                        (sys__node_array__set TP_C (sys__worker__id) (+ (nth TP_C (sys__worker__id)) 1))))
              (ai_thinkingmachines__inkling_2__experts_rows
                (nth HANDED_INPUTS_S_OF (sys__worker__id)) (nth TP_SLICE 3)
                (nth (nth EXPERTS_SLICE_OF (sys__worker__id)) (nth TP_LAYER (nth TP_A (sys__worker__id)))) (nth ROUTED_S_OF (sys__worker__id)))
              (nn__vector__partials_reduce GROUP (nth ROUTED_S_OF (sys__worker__id)) (nth ROUTED_S_OF (sys__worker__id)) (* (nth TP_SLICE 3) HIDDEN))
              (sys__node_array__set TP_C (sys__worker__id) 0)
              (while '(< (nth TP_C (sys__worker__id)) (nth TP_SLICE 0))
                     '(begin
                        (ai_thinkingmachines__inkling_2__after_experts_rows
                          (nth (nth LAYER_TABLES_OF (sys__worker__id)) (nth TP_LAYER (nth TP_A (sys__worker__id))))
                          (nth (nth APPLICATION_TABLES_OF (sys__worker__id)) (nth TP_A (sys__worker__id)))
                          (nth (nth WORK_SLICE_OF (sys__worker__id)) (nth TP_C (sys__worker__id)))
                          (nn__vector__view (nth ROUTED_S_OF (sys__worker__id)) (* (* (nth TP_C (sys__worker__id)) (nth TP_SLICE 2)) HIDDEN)
                                             (* (if (eq? (nth TP_C (sys__worker__id)) (- (nth TP_SLICE 0) 1)) (nth TP_SLICE 1) (nth TP_SLICE 2))
                                                HIDDEN))
                          (if (eq? (nth TP_C (sys__worker__id)) (- (nth TP_SLICE 0) 1)) (nth TP_SLICE 1) (nth TP_SLICE 2)))
                        (sys__node_array__set TP_C (sys__worker__id) (+ (nth TP_C (sys__worker__id)) 1))))
              (sys__node_array__set TP_A (sys__worker__id) (+ (nth TP_A (sys__worker__id)) 1))))
    (type stream)))

;; what a card's closure form sees: the closure starter bindings, the bindings as they stand
(closure_starter_bindings tp_names)
