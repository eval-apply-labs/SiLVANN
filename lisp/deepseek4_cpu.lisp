;; DEEPSEEK-V4's ROUTED EXPERTS ON THE CPU SOCKETS — what the card hands each socket, a layer at a time (▶ deepseek4.lisp).
;; A socket is a worker after the cards' — socket `s` is worker `s + FIRST_SOCKET` — and holds its part of every expert in
;; its own memory. Each closure form copies the card's handed input across and runs the layer HERE's third cell names over it, with
;; that socket's experts table: EX a position's, EXR a chunk's, each an array a socket of tables a layer. C_HANDED_INPUT C_ROUTED
;; C_HANDED_INPUTS C_RROWS are each socket's own buffers. Each closure form ends with the buffer it computed into, so that buffer is
;; its answer: the card, waiting on the answer, is left holding it.

(worker 1
  (closure_form xf (let ((s (- (sys__worker__id) FIRST_SOCKET)))
                     (nn__buffer__copy handed_input (nth C_HANDED_INPUT s) HANDED_INPUT_BYTES)
                     (ai_deepseek_4__experts (nth C_HANDED_INPUT s) picks (nth (nth EX s) (nth HERE 2)) (nth C_ROUTED s))
                     (nth C_ROUTED s)))
  ;; a chunk's: its hands across, every expert they picked once
  (closure_form xr (let ((s (- (sys__worker__id) FIRST_SOCKET)))
                     (nn__buffer__copy handed_inputs (nth C_HANDED_INPUTS s) (* (nth ROWS_N 0) HANDED_INPUT_ROW))
                     (ai_deepseek_4__experts_rows (nth C_HANDED_INPUTS s) (nth (nth EXR s) (nth HERE 2)) (nth C_RROWS s) (nth ROWS_N 0))
                     (nth C_RROWS s)))
  ;; the embedding the first socket's (EMBED_ON_CPU, ▶ deepseek4.lisp `embed_e`): a token's row, decoded from c_embedding
  ;; into c_emb
  (closure_form xe (let ((tok (nth EMB_TOK 0)))
                     (nn__vector__convert (nn__vector__matrix_row c_embedding tok) c_emb)
                     c_emb)))

;; what a socket's block sees: the closure forms, the tables, the card's handed input and picks — the closure starter bindings, the
;; bindings as they stand
(closure_starter_bindings names)
