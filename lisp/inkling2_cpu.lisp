;; INKLING 2 ON THE CPU — what the card hands the CPU worker: the routed experts, a layer's application at a time
;; (▶ inkling2.lisp `experts`): the handed input copied across — the router's input rotated, then the eight weights — and the
;; layer HERE names run over it by the model's own experts verb (ai_thinkingmachines__inkling_2's: nn's routed experts,
;; the activation soft-capped by the table's two caps) with that layer's experts table, the CPU worker's own. The
;; closure form ends with the buffer it summed into, so that buffer is its answer: the card, waiting on the answer, is left
;; holding it.

(worker 1
  (closure_form experts_closure_form
                (begin (nn__buffer__copy handed_input cpu_handed_input HANDED_INPUT_BYTES)
                       (ai_thinkingmachines__inkling_2__experts cpu_handed_input picks (nth EXPERTS_CPU (nth HERE 0)) cpu_routed)
                       cpu_routed))
  ;; a chunk's experts (▶ inkling2.lisp `experts_rows`): HERE's second its rows, every row's handed input — its picks in it —
  ;; copied across and run by the model's rows verb over that layer's table, the rows' sums its answer
  (closure_form experts_rows_closure_form
                (let ((row_count (nth HERE 1)))
                  (nn__buffer__copy handed_inputs cpu_handed_inputs (* row_count HANDED_INPUT_ROW_BYTES))
                  (ai_thinkingmachines__inkling_2__experts_rows cpu_handed_inputs row_count (nth EXPERTS_CPU (nth HERE 0)) cpu_routed_rows)
                  cpu_routed_rows))
  ;; ⭐ THE EXPERTS A SOCKET EACH (SOCKETS 2, ▶ inkling2.py `experts_sockets`): socket `socket` is worker CPU + socket
  ;; and holds its share of every layer's experts in its own memory, its buffers and tables the SOCKET_ arrays' place
  ;; `socket`; each copies the handed input — a chunk's handed inputs — across and sums the picks in its share, its sums its answer
  (closure_form socket_experts_closure_form
                (let ((socket (- (sys__worker__id) CPU)))
                  (nn__buffer__copy handed_input (nth SOCKET_HANDED_INPUT socket) HANDED_INPUT_BYTES)
                  (ai_thinkingmachines__inkling_2__experts (nth SOCKET_HANDED_INPUT socket) picks (nth (nth SOCKET_EXPERTS socket) (nth HERE 0))
                                                           (nth SOCKET_ROUTED socket))
                  (nth SOCKET_ROUTED socket)))
  (closure_form socket_experts_rows_closure_form
                (let ((socket (- (sys__worker__id) CPU)) (row_count (nth HERE 1)))
                  (nn__buffer__copy handed_inputs (nth SOCKET_HANDED_INPUTS socket) (* row_count HANDED_INPUT_ROW_BYTES))
                  (ai_thinkingmachines__inkling_2__experts_rows (nth SOCKET_HANDED_INPUTS socket) row_count
                                                                (nth (nth SOCKET_EXPERTS socket) (nth HERE 0))
                                                                (nth SOCKET_ROUTED_ROWS socket))
                  (nth SOCKET_ROUTED_ROWS socket)))
  ;; the embedding the CPU's (EMBED_ON_CPU, ▶ inkling2.lisp `embed`): a token's row — EMB_TOK's first — decoded from
  ;; c_embedding into c_emb, its answer: the card, waiting on it, copies the row across and un-rotates it
  (closure_form embedding_closure_form (let ((tok (nth EMB_TOK 0)))
                                    (nn__vector__convert (nn__vector__matrix_row c_embedding tok) c_emb)
                                    c_emb)))

;; what a CPU block sees: the closure forms, the tables, the card's handed input and picks — the closure starter
;; bindings, the bindings as they stand
(closure_starter_bindings names)
