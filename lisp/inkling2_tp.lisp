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
;;                        the others their picture — a prompt chunk's first position, and TP_N its rows
;;   TP_A TP_R            node arrays, a cell a card: the application a card's picture is at, and a chunk's row — a
;;                        picture writes no binding
;;   STREAM_OF LOOP_START_OF STATES_OF PASS_STATES_OF ONES_OF HAND_OF PICKS_OF ROUTED_OF WORK_OF LAYER_TABLES_OF
;;   APPLICATION_TABLES_OF EXPERTS_CARD_OF STREAM_ROWS_OF LOOP_START_ROWS_OF STATES_ROWS_OF PASS_STATES_ROWS_OF HANDS_OF
;;   ROUTED_ROWS_OF WORK_ROWS_OF
;;                        a card's own buffers and tables, an array indexed by its worker: a picture names them through
;;                        (sys__worker), as it cannot call a procedure


;; ── card 0: its share of the experts, the cards' sums added; an application with the group ─────────────────────────
(defun (experts_group layer_number)
  (begin (ai_thinkingmachines__inkling_2__experts hand picks (nth EXPERTS_CARD layer_number) routed)
         (nn__partials__reduce GROUP routed routed HIDDEN)))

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
         (nn__vector__copy loop_start stream HIDDEN)
         (let ((layer_number LOOP_FROM))
           (while '(< layer_number LOOP_TO)
                  '(begin (layer_group layer_number (+ application (- layer_number LOOP_FROM)) 1 pos ring_row)
                          (set! layer_number (+ layer_number 1)))))
         (type stream)))

;; a position: every other card handed its picture first, card 0's embedding every card's, card 0's layers, the
;; others' waited for last
(defun (position tok pos)
  (let ((ring_row (ring pos)) (card 1))
    (sys__node_array__set TP_POS 0 pos)
    (sys__node_array__set TP_POS 1 ring_row)
    (while '(< card CARDS) '(begin (sys__node_array__set TP_ASKED card (sys__scheduler__add card tp_names tp_card))
                                   (set! card (+ card 1))))
    (embed tok)
    (nn__partials__reduce GROUP stream stream HIDDEN)
    (run_group 0 LOOP_FROM 0 pos ring_row)
    (nn__vector__copy stream loop_start HIDDEN)
    (run_group LOOP_FROM LOOP_TO LOOP_FROM pos ring_row)
    (pass_group (+ LOOP_FROM (- LOOP_TO LOOP_FROM)) pos ring_row)
    (pass_group (+ LOOP_FROM (* 2 (- LOOP_TO LOOP_FROM))) pos ring_row)
    (run_group LOOP_TO LAYERS (+ LOOP_FROM (* 3 (- LOOP_TO LOOP_FROM))) pos ring_row)
    (set! card 1)
    (while '(< card CARDS) '(begin (sys__wait_for_result (nth TP_ASKED card)) (set! card (+ card 1))))
    (type stream)))


;; ── every other card: its stream from card 0's embedding, then the applications in turn — one picture, the same for
;;    each card ───────────────────────────────────────────────────────────────────────────────────────────────────────
(picture tp_card
  (begin
    (nn__vector__zero (nth STREAM_OF (sys__worker)) HIDDEN)
    (nn__partials__reduce GROUP (nth STREAM_OF (sys__worker)) (nth STREAM_OF (sys__worker)) HIDDEN)
    (sys__node_array__set TP_A (sys__worker) 0)
    (while '(< (nth TP_A (sys__worker)) APPLICATIONS)
           '(begin
              (if (eq? (nth TP_STEP (nth TP_A (sys__worker))) 1)
                  (nn__vector__copy (nth STREAM_OF (sys__worker)) (nth LOOP_START_OF (sys__worker)) HIDDEN)
                  (if (eq? (nth TP_STEP (nth TP_A (sys__worker))) 2)
                      (begin
                        (nn__vector__copy (nn__vector__range (nth STATES_OF (sys__worker)) (* 2 HIDDEN) HIDDEN)
                                          (nn__vector__range (nth PASS_STATES_OF (sys__worker)) 0 HIDDEN) HIDDEN)
                        (nn__rmsnorm__apply (nth STREAM_OF (sys__worker)) (nth ONES_OF (sys__worker))
                                            (nn__vector__range (nth PASS_STATES_OF (sys__worker)) HIDDEN HIDDEN) HIDDEN EPSILON)
                        (nn__vector__copy (nth LOOP_START_OF (sys__worker)) (nth STREAM_OF (sys__worker)) HIDDEN))
                      0))
              (ai_thinkingmachines__inkling_2__before_experts
                (nth (nth LAYER_TABLES_OF (sys__worker)) (nth TP_LAYER (nth TP_A (sys__worker))))
                (nth (nth APPLICATION_TABLES_OF (sys__worker)) (nth TP_A (sys__worker))) (nth WORK_OF (sys__worker))
                (nth TP_MESSAGES (nth TP_A (sys__worker))) (nth TP_POS 0) (nth TP_POS 1) (nth PICKS_OF (sys__worker)) GROUP)
              (ai_thinkingmachines__inkling_2__experts
                (nth HAND_OF (sys__worker)) (nth PICKS_OF (sys__worker))
                (nth (nth EXPERTS_CARD_OF (sys__worker)) (nth TP_LAYER (nth TP_A (sys__worker)))) (nth ROUTED_OF (sys__worker)))
              (nn__partials__reduce GROUP (nth ROUTED_OF (sys__worker)) (nth ROUTED_OF (sys__worker)) HIDDEN)
              (ai_thinkingmachines__inkling_2__after_experts
                (nth (nth LAYER_TABLES_OF (sys__worker)) (nth TP_LAYER (nth TP_A (sys__worker))))
                (nth (nth APPLICATION_TABLES_OF (sys__worker)) (nth TP_A (sys__worker))) (nth WORK_OF (sys__worker))
                (nth ROUTED_OF (sys__worker)))
              (sys__node_array__set TP_A (sys__worker) (+ (nth TP_A (sys__worker)) 1))))
    (type stream)))


;; ── a prompt's chunk as rows: card 0 embeds them, every card's rows the group's reduce of them, then the applications
;;    over the chunk with the group ────────────────────────────────────────────────────────────────────────────────────
(defun (experts_rows_group layer_number row_count)
  (begin (ai_thinkingmachines__inkling_2__experts_rows hands row_count (nth EXPERTS_CARD layer_number) routed_rows)
         (nn__partials__reduce GROUP routed_rows routed_rows (* row_count HIDDEN))))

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
         (nn__vector__copy loop_start_rows stream_rows (* row_count HIDDEN))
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
    (nn__partials__reduce GROUP stream_rows stream_rows (* row_count HIDDEN))
    (run_rows_group 0 LOOP_FROM 0 from_position row_count)
    (nn__vector__copy stream_rows loop_start_rows (* row_count HIDDEN))
    (run_rows_group LOOP_FROM LOOP_TO LOOP_FROM from_position row_count)
    (pass_rows_group (+ LOOP_FROM (- LOOP_TO LOOP_FROM)) from_position row_count)
    (pass_rows_group (+ LOOP_FROM (* 2 (- LOOP_TO LOOP_FROM))) from_position row_count)
    (run_rows_group LOOP_TO LAYERS (+ LOOP_FROM (* 3 (- LOOP_TO LOOP_FROM))) from_position row_count)
    (nn__vector__copy (part stream_rows (- row_count 1) HIDDEN) stream HIDDEN)
    (nn__vector__copy (part states_rows (- row_count 1) STATES_HALVES) states STATES_HALVES)
    (set! card 1)
    (while '(< card CARDS) '(begin (sys__wait_for_result (nth TP_ASKED card)) (set! card (+ card 1))))
    (type stream_rows)))

;; every other card: zeros where card 0 has the chunk's embeddings, the group's reduce of them its rows, then the
;; applications over the chunk in turn — a pass's end each row's, as `pass_end_rows`
(picture tp_rows_card
  (begin
    (nn__vector__zero (nth STREAM_ROWS_OF (sys__worker)) (* (nth TP_N 0) HIDDEN))
    (nn__partials__reduce GROUP (nth STREAM_ROWS_OF (sys__worker)) (nth STREAM_ROWS_OF (sys__worker)) (* (nth TP_N 0) HIDDEN))
    (sys__node_array__set TP_A (sys__worker) 0)
    (while '(< (nth TP_A (sys__worker)) APPLICATIONS)
           '(begin
              (if (eq? (nth TP_STEP (nth TP_A (sys__worker))) 1)
                  (nn__vector__copy (nth STREAM_ROWS_OF (sys__worker)) (nth LOOP_START_ROWS_OF (sys__worker))
                                    (* (nth TP_N 0) HIDDEN))
                  (if (eq? (nth TP_STEP (nth TP_A (sys__worker))) 2)
                      (begin
                        (sys__node_array__set TP_R (sys__worker) 0)
                        (while '(< (nth TP_R (sys__worker)) (nth TP_N 0))
                               '(begin
                                  (nn__vector__copy (nn__vector__range (nth STATES_ROWS_OF (sys__worker))
                                                                       (* (+ (* (nth TP_R (sys__worker)) STATES_ROWS) 2) HIDDEN) HIDDEN)
                                                    (nn__vector__range (nth PASS_STATES_ROWS_OF (sys__worker))
                                                                       (* (* (nth TP_R (sys__worker)) 2) HIDDEN) HIDDEN)
                                                    HIDDEN)
                                  (nn__rmsnorm__apply (nn__vector__range (nth STREAM_ROWS_OF (sys__worker)) (* (nth TP_R (sys__worker)) HIDDEN) HIDDEN)
                                                      (nth ONES_OF (sys__worker))
                                                      (nn__vector__range (nth PASS_STATES_ROWS_OF (sys__worker))
                                                                         (* (+ (* (nth TP_R (sys__worker)) 2) 1) HIDDEN) HIDDEN)
                                                      HIDDEN EPSILON)
                                  (sys__node_array__set TP_R (sys__worker) (+ (nth TP_R (sys__worker)) 1))))
                        (nn__vector__copy (nth LOOP_START_ROWS_OF (sys__worker)) (nth STREAM_ROWS_OF (sys__worker))
                                          (* (nth TP_N 0) HIDDEN)))
                      0))
              (ai_thinkingmachines__inkling_2__before_experts_rows
                (nth (nth LAYER_TABLES_OF (sys__worker)) (nth TP_LAYER (nth TP_A (sys__worker))))
                (nth (nth APPLICATION_TABLES_OF (sys__worker)) (nth TP_A (sys__worker))) (nth WORK_ROWS_OF (sys__worker))
                (nth TP_MESSAGES (nth TP_A (sys__worker))) (nth TP_POS 0) (nth TP_N 0) GROUP)
              (ai_thinkingmachines__inkling_2__experts_rows
                (nth HANDS_OF (sys__worker)) (nth TP_N 0)
                (nth (nth EXPERTS_CARD_OF (sys__worker)) (nth TP_LAYER (nth TP_A (sys__worker)))) (nth ROUTED_ROWS_OF (sys__worker)))
              (nn__partials__reduce GROUP (nth ROUTED_ROWS_OF (sys__worker)) (nth ROUTED_ROWS_OF (sys__worker))
                                    (* (nth TP_N 0) HIDDEN))
              (ai_thinkingmachines__inkling_2__after_experts_rows
                (nth (nth LAYER_TABLES_OF (sys__worker)) (nth TP_LAYER (nth TP_A (sys__worker))))
                (nth (nth APPLICATION_TABLES_OF (sys__worker)) (nth TP_A (sys__worker))) (nth WORK_ROWS_OF (sys__worker))
                (nth ROUTED_ROWS_OF (sys__worker)) (nth TP_N 0))
              (sys__node_array__set TP_A (sys__worker) (+ (nth TP_A (sys__worker)) 1))))
    (type stream)))

;; what a card's picture sees: the bindings as they stand
(view tp_names)
