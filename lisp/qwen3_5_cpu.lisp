;; QWEN 3.5's ROUTED EXPERTS ON THE CPU — what the card hands the CPU worker, a layer at a time (▶ qwen3_5.lisp ④ ⑤).
;; Each closure form copies the card's handed input across and runs the layer HERE names over it, with that layer's experts table,
;; which is the CPU worker's own: EXPERTS_CPU a position's, EXPERTS_CPU_ROWS a chunk's. Each ends with the buffer it
;; computed into, so that buffer is its answer: the card, waiting on the answer, is left holding it.

(worker 1                                     ; the CPU: a tensor-parallel group's boot moves it after its cards
  ;;   and where the card guessed the next layer's picks (AHEAD_NEXT, NN-138), the first of the guess the CPU does not hold
  ;;   read ahead from the disk — AHEAD experts, or as many as the disk starts while a layer computes
  (closure_form xq (begin (nn__buffer__copy handed_input c_handed_input HANDED_INPUT_BYTES)
                          (if (< 0 (nth AHEAD_NEXT (nth HERE 0)))
                              (ai_qwen_3__experts c_handed_input picks (nth EXPERTS_CPU (nth HERE 0)) c_routed
                                                  guess (nth EXPERTS_CPU (nth AHEAD_NEXT (nth HERE 0))) AHEAD 1)
                              (ai_qwen_3__experts c_handed_input picks (nth EXPERTS_CPU (nth HERE 0)) c_routed))
                          c_routed))
  ;; the card's tier visited and the card waited for (▶ qwen3_5.lisp ⑤): the handed input read beside the card's experts
  (closure_form xq_ready (begin (nn__buffer__copy handed_input c_handed_input HANDED_INPUT_BYTES 1)
                                (ai_qwen_3__experts c_handed_input picks (nth EXPERTS_CPU (nth HERE 0)) c_routed)
                                c_routed))
  ;; ⭐ THE EXPERTS A SOCKET EACH (SOCKETS 2, ▶ qwen3_5.py `experts_sockets`): socket `socket` is worker CPU + socket and
  ;; holds its share of every layer's experts — SOCKET_COUNT's from SOCKET_FIRST's — which its table counts from 0.
  ;; ai_qwen_3's experts verb computes the picks its table counts and leaves one past them to another worker, so the
  ;; socket's own copy of the picks is in the share's numbers: a pick of the share less its first, any other — another
  ;; share's, or one a card's tier marked held — its count. Then the handed input across (beside a tier, as `xq_ready`'s) and the
  ;; share's sum, its answer.
  (closure_form socket_xq
                (let ((socket (- (sys__worker__id) CPU)) (pick_place 0))
                  (let ((share_first (nth SOCKET_FIRST socket)) (share_count (nth SOCKET_COUNT socket))
                        (own_picks (nth SOCKET_PICKS socket)))
                    (while '(< pick_place PICK_COUNT)
                           '(let ((pick (nth picks pick_place)))
                              (sys__node_array__set own_picks pick_place
                                                    (if (< pick share_first) share_count
                                                        (if (< pick (+ share_first share_count)) (- pick share_first) share_count)))
                              (set! pick_place (+ pick_place 1))))
                    (if CARD_TIER
                        (nn__buffer__copy handed_input (nth SOCKET_HANDED_INPUT socket) HANDED_INPUT_BYTES 1)
                        (nn__buffer__copy handed_input (nth SOCKET_HANDED_INPUT socket) HANDED_INPUT_BYTES))
                    (ai_qwen_3__experts (nth SOCKET_HANDED_INPUT socket) own_picks (nth (nth SOCKET_EXPERTS socket) (nth HERE 0))
                                        (nth SOCKET_ROUTED socket))
                    (nth SOCKET_ROUTED socket))))
  (closure_form xr (begin (nn__buffer__copy handed_inputs c_handed_inputs HANDED_INPUTS_BYTES)
                          (ai_qwen_3__experts_rows c_handed_inputs (nth EXPERTS_CPU_ROWS (nth HERE 0)) c_rrows (nth nrows 0))
                          c_rrows))
  ;; the embedding the CPU's (EMBED_ON_CPU, ▶ qwen3_5.lisp `embed_into`): a token's row decoded from c_embedding into
  ;; c_emb, and a prompt chunk's — EMB_TOK's count of PROMPT's tokens — into c_embs, a row each
  (closure_form xe (let ((tok (nth EMB_TOK 0)))
                     (nn__vector__convert (nn__vector__matrix_row c_embedding tok) c_emb)
                     c_emb))
  (closure_form xer (let ((i 0) (at 0) (n (nth EMB_TOK 1)))
                      (while '(< i n)
                             '(let ((tok (nth PROMPT i)))
                                (nn__vector__convert (nn__vector__matrix_row c_embedding tok) (nn__vector__view c_embs at HIDDEN))
                                (set! at (+ at HIDDEN)) (set! i (+ i 1))))
                      c_embs)))

;; what a CPU block sees: the closure forms, the tables, the card's handed input and picks — the closure starter
;; bindings, the bindings as they stand
(closure_starter_bindings names)
