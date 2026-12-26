;; GLM 5.3's ROUTED EXPERTS ON THE CPU SOCKETS — what the card hands each socket, a layer at a time (▶ glm5.lisp).
;; A socket is a worker after the cards' — socket `s` is worker `s + FIRST_SOCKET` — and holds its part of every expert in its own
;; memory. Each closure form copies the card's handed input across and runs the layer HERE names over it, with that socket's experts
;; table: EX a position's, EXR a chunk's, each an array a socket of arrays a layer. C_HANDED_INPUT C_ROUTED C_HANDED_INPUTS C_RROWS are
;; each socket's own buffers. Each closure form ends with the buffer it computed into, so that buffer is its answer: the
;; card, waiting on the answer, is left holding it.

(worker 1
  ;;   and where the card guessed the next MoE layer's picks (AHEAD_NEXT, NN-138), this socket's part of the first of the
  ;;   guess it does not hold read ahead from the disk — AHEAD experts, or as many as the disk reads while a layer computes,
  ;;   an expert a part on each of the SOCKETS
  ;; ⛳ THE HANDED INPUT READ BESIDE THE CARD'S QUEUE (`1`): the router read its picks back before the sockets were started, so the
  ;;   handed input is whole. Read after the queue instead, each socket waited for the shared expert queued behind the start, and
  ;;   the card's launches for it waited behind their copies — MEASURED 2026-10-30, debian01 (the DL380), GLM on one card,
  ;;   no tier: 11.42 and 11.44 tokens/s against 12.10 and 12.02, the same tokens (measurements/2026-10-30_nn146_verbs_dl380.md)
  (closure_form xf (let ((s (- (sys__worker__id) FIRST_SOCKET)))
                     (nn__buffer__copy handed_input (nth C_HANDED_INPUT s) HANDED_INPUT_BYTES 1)
                     (if (< 0 (nth AHEAD_NEXT (nth HERE 0)))
                         (ai_z__glm_5_3__experts (nth C_HANDED_INPUT s) picks (nth (nth EX s) (nth HERE 0)) (nth C_ROUTED s)
                                                 guess (nth (nth EX s) (nth AHEAD_NEXT (nth HERE 0))) AHEAD SOCKETS)
                         (ai_z__glm_5_3__experts (nth C_HANDED_INPUT s) picks (nth (nth EX s) (nth HERE 0)) (nth C_ROUTED s)))
                     (nth C_ROUTED s)))
  ;; the card's tier visited and the card waited for (▶ glm5.lisp `tier_and_sockets`, VISIT_FIRST): the handed input read beside
  ;;   the card's experts
  (closure_form xf_ready (let ((s (- (sys__worker__id) FIRST_SOCKET)))
                           (nn__buffer__copy handed_input (nth C_HANDED_INPUT s) HANDED_INPUT_BYTES 1)
                           (ai_z__glm_5_3__experts (nth C_HANDED_INPUT s) picks (nth (nth EX s) (nth HERE 0)) (nth C_ROUTED s))
                           (nth C_ROUTED s)))
  ;; a seat's (▶ glm5.lisp's two seats): the seat in HERE's second cell, its handed input, its picks and its own buffers here
  (closure_form xf2 (let ((s (- (sys__worker__id) FIRST_SOCKET)) (k (nth HERE 1)))
                      (nn__buffer__copy (nth HANDED_INPUT_OF k) (nth (nth C_HANDED_INPUT_OF k) s) HANDED_INPUT_BYTES 1)
                      (ai_z__glm_5_3__experts (nth (nth C_HANDED_INPUT_OF k) s) (nth PICKS_OF k) (nth (nth EX s) (nth HERE 0))
                                              (nth (nth C_ROUTED_OF k) s))
                      (nth (nth C_ROUTED_OF k) s)))
  (closure_form xr (let ((s (- (sys__worker__id) FIRST_SOCKET)))
                     (nn__buffer__copy handed_inputs (nth C_HANDED_INPUTS s) (* (nth nrows 0) HANDED_INPUT))   ; the chunk's rows, not a whole chunk's
                     (ai_z__glm_5_3__experts_rows (nth C_HANDED_INPUTS s) (nth (nth EXR s) (nth HERE 0)) (nth C_RROWS s) (nth nrows 0))
                     (nth C_RROWS s)))
  ;; the embedding the first socket's (EMBED_ON_CPU, ▶ glm5.lisp `embed_e`): a token's row, decoded from c_embedding into c_emb
  ;; a draft's check (▶ glm5_mtp.lisp `ck`): the first position's handed input and the second's, each socket handed the layer
  ;;   HERE names, each answered as the buffer it computed into
  (closure_form xfp (let ((s (- (sys__worker__id) 1)))
                      (nn__buffer__copy handed_input (nth C_HANDED_INPUT s) HANDED_INPUT_BYTES)
                      (ai_z__glm_5_3__experts (nth C_HANDED_INPUT s) picks (nth (nth EX s) (nth HERE 0)) (nth C_ROUTED s))
                      (nth C_ROUTED s)))
  (closure_form xfq (let ((s (- (sys__worker__id) 1)))
                      (nn__buffer__copy handed_input2 (nth C_HANDED_INPUT2 s) HANDED_INPUT_BYTES)
                      (ai_z__glm_5_3__experts (nth C_HANDED_INPUT2 s) picks2 (nth (nth EX s) (nth HERE 0)) (nth C_ROUTED2 s))
                      (nth C_ROUTED2 s)))
  (closure_form xe (let ((tok (nth EMB_TOK 0)))
                     (nn__vector__convert (nn__vector__matrix_row c_embedding tok) c_emb)
                     c_emb)))

;; what a socket's block sees: the closure forms, the tables, the card's handed input, picks and guess — the closure
;; starter bindings, the bindings as they stand
(closure_starter_bindings names)
