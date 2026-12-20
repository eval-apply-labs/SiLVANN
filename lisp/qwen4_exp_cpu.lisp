;; QWEN3.8-FLASH-NEXT's ROUTED EXPERTS ON THE CPU — what the card hands the CPU worker, a layer at a time (▶
;; qwen4_exp.lisp `close`): the handed input copied across — the router's input rotated, then the ten weights, in
;; ai_qwen_3's handed-input layout — and the layer HERE names run over it with that layer's experts table, the CPU
;; worker's own; where the card guessed the next layer's picks (AHEAD_NEXT, NN-138), the first of the guess the CPU does
;; not hold read ahead from the disk — AHEAD experts, or as many as the disk starts while a layer computes. Each closure
;; form ends with the buffer it computed into, so that buffer is its answer: the card, waiting on the answer, is left
;; holding it.

(worker 1
  (closure_form routed_sum (begin (nn__buffer__copy handed_input cpu_handed_input HANDED_INPUT_BYTES)
                          (if (< 0 (nth AHEAD_NEXT (nth HERE 0)))
                              (ai_qwen_3__experts cpu_handed_input picks (nth EXPERTS_CPU (nth HERE 0)) cpu_routed
                                                  guess (nth EXPERTS_CPU (nth AHEAD_NEXT (nth HERE 0))) AHEAD 1)
                              (ai_qwen_3__experts cpu_handed_input picks (nth EXPERTS_CPU (nth HERE 0)) cpu_routed))
                          cpu_routed))
  ;; the card's tier visited and the card waited for (CARD_TIER, ▶ qwen4_exp.lisp's tiered `close`): the handed input
  ;; read beside the card's own experts, and only the picks the tier did not mark — with A's products apart
  ;; (EXPERTS_APART, the table's cell 4) cpu_routed a float a pick, the card's picks' slots 0
  (closure_form routed_sum_beside_tier (begin (nn__buffer__copy handed_input cpu_handed_input HANDED_INPUT_BYTES 1)
                                (ai_qwen_3__experts cpu_handed_input picks (nth EXPERTS_CPU (nth HERE 0)) cpu_routed)
                                cpu_routed))
  ;; a prompt's chunk (▶ qwen4_exp.lisp `rows_layer`): its HERE 1 handed-input rows copied across in one, the layer's
  ;; routed experts once over them, expert-major, into cpu_routed_rows
  (closure_form routed_rows_sum
                (begin (nn__buffer__copy handed_inputs cpu_handed_inputs (* (nth HERE 1) HANDED_INPUT_ROW))
                       (ai_qwen_3__experts_rows cpu_handed_inputs (nth EXPERTS_CPU_ROWS (nth HERE 0)) cpu_routed_rows
                                                (nth HERE 1))
                       cpu_routed_rows))
  ;; ⭐ THE EXPERTS A SOCKET EACH (EXPERT_SOCKETS 2, ▶ qwen4_exp.py `experts_sockets`): socket `socket` is worker CPU +
  ;; socket and holds its share of every layer's experts whole — SOCKET_COUNT's from SOCKET_FIRST's — which its table
  ;; counts from 0. ai_qwen_3's experts verb computes the picks its table counts and leaves one past them to another
  ;; worker, so the socket's own copy of the picks is in the share's numbers: a pick of the share less its first, any
  ;; other — another share's, or one a card's tier marked held — its count. Then the handed input across (beside a tier,
  ;; as `routed_sum_beside_tier`'s) and the share's sum, its answer — with A's products apart (EXPERTS_APART) its picks'
  ;; products, a float a pick, every other pick's slot 0.
  (closure_form socket_routed_sum
                (let ((socket (- (sys__worker__id) CPU)) (pick_place 0))
                  (let ((share_first (nth SOCKET_FIRST socket)) (share_count (nth SOCKET_COUNT socket))
                        (own_picks (nth SOCKET_PICKS socket)))
                    (while '(< pick_place TOPK)
                           '(let ((pick (nth picks pick_place)))
                              (sys__node_array__set own_picks pick_place
                                                    (if (< pick share_first) share_count
                                                        (if (< pick (+ share_first share_count)) (- pick share_first)
                                                            share_count)))
                              (set! pick_place (+ pick_place 1))))
                    (if CARD_TIER
                        (nn__buffer__copy handed_input (nth SOCKET_HANDED_INPUT socket) HANDED_INPUT_BYTES 1)
                        (nn__buffer__copy handed_input (nth SOCKET_HANDED_INPUT socket) HANDED_INPUT_BYTES))
                    (ai_qwen_3__experts (nth SOCKET_HANDED_INPUT socket) own_picks (nth (nth SOCKET_EXPERTS socket)
                                                                                        (nth HERE 0))
                                        (nth SOCKET_ROUTED socket))
                    (nth SOCKET_ROUTED socket))))
  ;; ⭐ THE EXPERTS OVER TWO SOCKETS (SOCKETS 2, ▶ qwen4_exp.py `sockets`): socket `socket` is worker CPU + socket and
  ;; holds its part of every expert in its own memory, its tables SOCKET_PART_EXPERTS's and its buffers
  ;; SOCKET_PART_HANDED_INPUT SOCKET_PART_ACTIVATIONS SOCKET_PART_OTHER SOCKET_PART_ROUTED's. First the handed input
  ;; copied across and its activations — every pick's I halves, its own half in their places, zeros elsewhere; beside a
  ;; card's tier (CARD_TIER) the handed input read beside the card's own experts, as `routed_sum_beside_tier`'s, and the
  ;; picks the tier marked left out
  (closure_form socket_activations (let ((socket (- (sys__worker__id) CPU)))
                     (if CARD_TIER
                         (nn__buffer__copy handed_input (nth SOCKET_PART_HANDED_INPUT socket) HANDED_INPUT_BYTES 1)
                         (nn__buffer__copy handed_input (nth SOCKET_PART_HANDED_INPUT socket) HANDED_INPUT_BYTES))
                     (ai_qwen_3__experts_up (nth SOCKET_PART_HANDED_INPUT socket) picks
                                            (nth (nth SOCKET_PART_EXPERTS socket) (nth HERE 0))
                                            (nth SOCKET_PART_ACTIVATIONS socket))))
  ;; then, both sockets' activations made, the other's copied across and this socket's rows of the routed sum — its
  ;; answer, SOCKET_PART_ROUTED's
  (closure_form socket_part_sum
                (let ((socket (- (sys__worker__id) CPU)))
                  (nn__buffer__copy (nth SOCKET_PART_ACTIVATIONS (- 1 socket)) (nth SOCKET_PART_OTHER socket)
                                    ACTIVATION_BYTES)
                  (ai_qwen_3__experts_down (nth SOCKET_PART_HANDED_INPUT socket) picks
                                           (nth (nth SOCKET_PART_EXPERTS socket) (nth HERE 0))
                                           (nth SOCKET_PART_ACTIVATIONS socket) (nth SOCKET_PART_OTHER socket)
                                           (nth SOCKET_PART_ROUTED socket))
                  (nth SOCKET_PART_ROUTED socket))))

;; what a CPU block sees: the closure forms, the tables, the card's handed input and picks — the closure starter
;; bindings, the bindings as they stand
(closure_starter_bindings names)
