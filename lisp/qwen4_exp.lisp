;; QWEN 4 AND QWEN 3.8 FLASH-NEXT — `qwen4_exp`: Gated DeltaNet and Qwen Sparse Attention, four residual streams joined
;; by a gated residual at every site, routed experts with a shared one, and an n-gram memory at one layer.
;;
;; Each site is either ai_qwen_4's verb (VERBS, the default) or the sequence of nn's words that verb launches, over its
;; layer's table: the words are the reference, checked against test/src_qwen4_exp_oracle.py, and the verbs are checked
;; against the words (▶ src/docs/design/qwen4_exp.md ③). A token is `(begin (position token index) (head))`, a position
;; at a time, and an answer is `(generate token index count …)` (▶ generate.lisp). The routed experts are the CPU's
;; (▶ qwen4_exp_cpu.lisp), and the card computes the shared expert while they run. The four streams are fp32, as
;; DeepSeek's are.
;;
;; What the boot binds before this file is read (▶ qwen4_exp.py `_bindings`):
;;   the shape       HIDDEN · STREAMS STREAMS_WIDTH — the streams and their four widths together · RANK — the gated
;;                   residual's rank, padded to the rotation's ladder (RANK_BLOCKS RANK_BLOCK_COUNT) · the DeltaNet's
;;                   DELTANET_KEY_HEADS DELTANET_VALUE_HEADS DELTANET_HEAD_DIM DELTANET_KEY_WIDTH DELTANET_VALUE_WIDTH
;;                   CONVOLUTION_CHANNELS · the attention's QUERY_HEADS KV_HEADS HEAD_DIM QUERY_WIDTH KV_WIDTH ROTARY
;;                   THETA · the experts' EXPERTS TOPK INTERMEDIATE · the n-gram memory's CONVOLUTION_TAPS DILATION ·
;;                   VOCAB EPSILON RUN HIDDEN_BYTES HANDED_INPUT_BYTES CARD CPU · QUARTER TWO NEG, the program's float
;;                   constants · GATE_SIGMOID, the DeltaNet's output gate · GUESS AHEAD — the next layer's picks
;;                   guessed, and how many of them the CPU reads ahead (0: as many as the disk starts)
;;                   EMBEDDING — the embedding, a TurboQuant matrix in RAM a row of which the card reads
;;                   (`nn__vector__matrix_row`) · HEAD_CODES HEAD_SCALES HEAD_BITS · HEAD_TABLE, the last mixer's table
;;   a layer each    arrays indexed by the layer's place in RUN: TABLES (its table: a matrix three cells — codes,
;;                   scales, bits — at its C_ cell, a norm or a vector one), ATTENTION_AT and NGRAM_AT (true for an
;;                   attention layer, for the n-gram layer), AHEAD_NEXT (the next layer, where its experts are read
;;                   ahead; 0 where none), DELTANET_STATES CONVOLUTION_WINDOWS (a DeltaNet layer's state and its
;;                   convolution's window), KEY_CACHES VALUE_CACHES INDEXER_KEYS INDEXER_BLOCKS (an attention layer's
;;                   cache, and its indexer's keys a position and a block each, which the verbs' sparse attention
;;                   reads), NGRAM_HISTORIES (the n-gram layer's normed values, a position each)
;;   the buffers     streams, fp32 · the gated residual's normed_streams … sum_of_four_streams and injection, its
;;                   after-step's injection_mix (with mix_add and mix_difference, the n-gram site's) · a mixer's
;;                   mixer_input and mixer_output, the DeltaNet's deltanet_… and decay_…, the attention's queries
;;                   new_keys new_values attention_… · the MoE's expert_input expert_injection router_logits
;;                   handed_input picks routed shared_output layer_output · the n-gram site's ngram_row (a position's
;;                   rows of the table, ▶ `position`), previous_tokens (the two tokens before it), NGRAM_TABLE · a
;;                   prompt chunk's, a row a position: streams_rows ngram_rows angles_rows router_logits_rows
;;                   handed_inputs expert_input_rows expert_input_rotated_rows expert_injection_rows shared_output_rows
;;                   routed_rows, and its `tokens` (▶ qwen4_exp.py `_buffers`) · HANDED_INPUT_ROW HANDED_INPUT_HALVES
;;                   HANDED_INPUT_PICKS_AT HANDED_INPUT_WEIGHTS_AT, a handed input's row layout (ai_qwen_3's
;;                   AI_QWEN_3__HAND__ROW)
;;   the verbs       VERBS (true: the sites ai_qwen_4's verbs, false: nn's words) · LAYER_SHAPE and ROWS_SHAPE, the
;;                   shapes they read, a position's and a chunk's · layer_scratch rows_scratch, their scratch
;;   the sockets     SOCKETS (1, or 2: the experts' parts over two CPU workers, CPU and CPU + 1) · ACTIVATION_BYTES, a
;;                   socket's activations · with two: routed_second (the routed sum's second half), and the CPU's arrays
;;                   SOCKET_PART_EXPERTS SOCKET_PART_HANDED_INPUT SOCKET_PART_ACTIVATIONS SOCKET_PART_OTHER
;;                   SOCKET_PART_ROUTED (▶ qwen4_exp_cpu.lisp `socket_activations` `socket_part_sum`)
;;   A's products    EXPERTS_APART (▶ qwen4_exp.py, the experts summed over two workers in A) · PRODUCTS_FLOATS
;;                   PRODUCTS_BYTES, a position's products, a float a pick · card_products (the tier's picks') ·
;;                   cpu_products second_socket_products (the CPU workers' copied across)
;;   the seats       CARDS, SEATS (a card's) · CARD, this card's worker · each seat's names are its own view's: the
;;                   program's names bound to that seat's buffers and state, `names` the view its CPU experts run in,
;;                   HERE what its steps carry (▶ the chain, qwen4_exp.py `load`); every seat's `close` hands the CPU
;;                   its experts with `sys__scheduler__add`, which queues them, so seats on their own chains share the
;;                   CPU in the order their requests arrive (▶ sys's scheduler__header.cuh)


;; ── `project`: a table's matrix times a vector, the vector rotated where the matrix is quantised, plain at 16 bits ───
;; a part of an fp32 carrier — the streams, a chunk's rows of them, the mixes, the angles: buffers nobody typed, which
;; ai_qwen_4's verbs read raw — as a vector of its floats, `count` of them from float `start`, for nn's typed verbs
(defun (floats buffer start count) (nn__vector__view buffer start count nn__vector__datatype__fp32))

(defun (project table cell plain rotated output rows columns)
  (nn__turboquant__gemv (nth table cell) (nth table (+ cell 1)) (if (eq? (nth table (+ cell 2)) 16) plain rotated)
                        output rows columns (nth table (+ cell 2))))

;; the rank's rotation as the pack's ladder makes it — a 256 then a 128 — which `nn__hadamard__rotate` does not place
;; below 512 (▶ the design note: the rotation's rule to bring to the format)
;; the rank turned as the pack turned its columns: block by block down the ladder, RANK_BLOCKS — Flash-Next's 384 a 256
;; and a 128, Qwen 4's 256 one block
(defun (rotate_rank input output)
  (let ((index 0) (offset 0))
    (while '(< index RANK_BLOCK_COUNT)
           '(let ((width (nth RANK_BLOCKS index)))
              (nn__hadamard__blocks (nn__vector__view input offset width) signs (nn__vector__view output offset width)
                                    width width 0)
              (set! offset (+ offset width))
              (set! index (+ index 1))))
    output))


;; ── the gated residual ───────────────────────────────────────────────────────────────────────────────────────────────
;; its before-step over the fp32 streams: each stream normed by its slice of the gain, the mix's two maps (the rank
;; padded at the front, so its first values are 0), the weighted mean over the streams into `into`, and the four
;; injection weights into `injection` — none for the last mixer, whose `injection_cell` is 0
(defun (mix_streams table norm_cell down_cell up_cell injection_cell into weights_into)
  (let ((stream 0))
    (while '(< stream STREAMS)
           '(begin (nn__vector__rmsnorm_fp32_fp16_fp16 (floats streams (* stream HIDDEN) HIDDEN)
                                                       (nn__vector__view (nth table norm_cell) (* stream HIDDEN) HIDDEN
                                                                         nn__vector__datatype__fp16)
                                                       EPSILON
                                                       (nn__vector__view normed_streams (* stream HIDDEN) HIDDEN))
                   (set! stream (+ stream 1))))
    (nn__hadamard__rotate normed_streams signs normed_streams_rotated STREAMS_WIDTH)
    (project table down_cell normed_streams normed_streams_rotated rank_down RANK STREAMS_WIDTH)
    (nn__vector__scale rank_down QUARTER rank_scaled)
    (nn__vector__silu_multiply rank_scaled (nn__vector__view ones 0 RANK) rank_activated)
    (rotate_rank rank_activated rank_activated_rotated)
    (project table up_cell rank_activated rank_activated_rotated stream_gates STREAMS_WIDTH RANK)
    (nn__vector__sigmoid stream_gates stream_gates_sigmoid)
    (nn__vector__pointwise_multiply stream_gates_sigmoid normed_streams gated_streams)
    (nn__vector__add (nn__vector__view gated_streams 0 HIDDEN) (nn__vector__view gated_streams HIDDEN HIDDEN)
                     sum_of_two_streams)
    (nn__vector__add sum_of_two_streams (nn__vector__view gated_streams (* 2 HIDDEN) HIDDEN) sum_of_three_streams)
    (nn__vector__add sum_of_three_streams (nn__vector__view gated_streams (* 3 HIDDEN) HIDDEN) sum_of_four_streams)
    (nn__vector__scale sum_of_four_streams QUARTER into)
    (if (< 0 injection_cell)
        (begin (project table injection_cell normed_streams normed_streams_rotated injection_logits STREAMS
                        STREAMS_WIDTH)
               (nn__vector__scale (nn__vector__view injection_logits 0 STREAMS) QUARTER
                                  (nn__vector__view injection_scaled 0 STREAMS))
               (nn__vector__sigmoid (nn__vector__view injection_scaled 0 STREAMS)
                                    (nn__vector__view injection_sigmoid 0 STREAMS))
               (nn__vector__scale (nn__vector__view injection_sigmoid 0 STREAMS) TWO
                                  (nn__vector__view weights_into 0 STREAMS)))
        (type into))))

;; its after-step: stream j += its injection weight j · the answer — `injection_mix` holds no pre, the weights as post,
;; the identity as comb
(defun (inject answer weights)
  (begin (nn__vector__convert_fp16_fp32 (nn__vector__view weights 0 STREAMS) (floats injection_mix STREAMS STREAMS))
         (nn__vector__attention_hyper_connection_post_fp32 streams answer injection_mix streams HIDDEN STREAMS)))


;; ── the DeltaNet: its gates, the conv, then every head's step in one launch, its output gate a sigmoid ──────────────
(defun (deltanet table state window)
  (begin
    (nn__hadamard__rotate mixer_input signs mixer_input_rotated HIDDEN)
    (project table C_DELTANET_QKV mixer_input mixer_input_rotated deltanet_qkv CONVOLUTION_CHANNELS HIDDEN)
    (project table C_DELTANET_Z mixer_input mixer_input_rotated deltanet_output_gate DELTANET_VALUE_WIDTH HIDDEN)
    (project table C_DELTANET_A mixer_input mixer_input_rotated deltanet_a DELTANET_VALUE_HEADS HIDDEN)
    (project table C_DELTANET_B mixer_input mixer_input_rotated deltanet_b DELTANET_VALUE_HEADS HIDDEN)
    (nn__vector__sigmoid deltanet_b deltanet_beta)
    (nn__vector__add deltanet_a
                     (nn__vector__view (nth table C_DELTANET_DT_BIAS) 0 DELTANET_VALUE_HEADS nn__vector__datatype__fp16)
                     decay_sum)
    (nn__vector__softplus decay_sum decay_softplus)
    (nn__vector__exp (nn__vector__view (nth table C_DELTANET_A_LOG) 0 DELTANET_VALUE_HEADS nn__vector__datatype__fp16)
                     decay_exp)
    (nn__vector__pointwise_multiply decay_softplus decay_exp decay_product)
    (nn__vector__scale decay_product NEG decay)
    (nn__deltanet__conv_step (nth table C_DELTANET_CONVOLUTION) window deltanet_qkv deltanet_convolved
                             CONVOLUTION_CHANNELS)
    (nn__vector__deltanet_step state deltanet_convolved deltanet_output_gate deltanet_beta decay
                               (nth table C_DELTANET_NORM) deltanet_core DELTANET_KEY_HEADS DELTANET_VALUE_HEADS
                               DELTANET_HEAD_DIM 'sigmoid)
    (nn__hadamard__rotate deltanet_core signs deltanet_core_rotated DELTANET_VALUE_WIDTH)
    (project table C_DELTANET_OUT deltanet_core deltanet_core_rotated mixer_output HIDDEN DELTANET_VALUE_WIDTH)))


;; ── the attention: per-head q and k norms, rope on each head's first ROTARY, the cache, the sigmoid gate ─────────────
;; ⛳ QSA's indexer is ai_qwen_4's verbs' (the indexer's keys and blocks theirs): up to 2,051 positions it chooses every
;;   block, and the boot holds these words' context below that (`verbs` false)
(defun (attention table key_cache value_cache indexer_keys_of_layer indexer_blocks_of_layer index)
  (begin
    (nn__hadamard__rotate mixer_input signs mixer_input_rotated HIDDEN)
    (project table C_QUERY mixer_input mixer_input_rotated queries_and_gates (* 2 QUERY_WIDTH) HIDDEN)
    (project table C_KEY mixer_input mixer_input_rotated new_keys KV_WIDTH HIDDEN)
    (project table C_VALUE mixer_input mixer_input_rotated new_values KV_WIDTH HIDDEN)
    (let ((query_head 0))
      (while '(< query_head QUERY_HEADS)
             '(begin (nn__vector__rmsnorm (nn__vector__view queries_and_gates (* query_head (* 2 HEAD_DIM)) HEAD_DIM)
                                          (nn__vector__view (nth table C_QUERY_NORM) 0 HEAD_DIM
                                                            nn__vector__datatype__fp16)
                                          EPSILON (nn__vector__view queries (* query_head HEAD_DIM) HEAD_DIM))
                     (nn__vector__rope_apply (nn__vector__view queries (* query_head HEAD_DIM) ROTARY) angles
                                             (nn__vector__view queries (* query_head HEAD_DIM) ROTARY) 1 ROTARY)
                     (nn__vector__sigmoid (nn__vector__view queries_and_gates (+ (* query_head (* 2 HEAD_DIM)) HEAD_DIM)
                                                            HEAD_DIM)
                                          (nn__vector__view query_gates (* query_head HEAD_DIM) HEAD_DIM))
                     (set! query_head (+ query_head 1)))))
    (let ((kv_head 0))
      (while '(< kv_head KV_HEADS)
             '(let ((place (* (+ (* index KV_HEADS) kv_head) HEAD_DIM)))
                (nn__vector__rmsnorm (nn__vector__view new_keys (* kv_head HEAD_DIM) HEAD_DIM)
                                     (nn__vector__view (nth table C_KEY_NORM) 0 HEAD_DIM nn__vector__datatype__fp16)
                                     EPSILON (nn__vector__view key_cache place HEAD_DIM nn__vector__datatype__fp16))
                (nn__vector__rope_apply (nn__vector__view key_cache place ROTARY) angles
                                        (nn__vector__view key_cache place ROTARY) 1 ROTARY)
                (set! kv_head (+ kv_head 1)))))
    (nn__vector__copy new_values (nn__vector__view value_cache (* index KV_WIDTH) KV_WIDTH nn__vector__datatype__fp16))
    (nn__vector__attention_decode queries key_cache value_cache attention_scores attention_output QUERY_HEADS KV_HEADS
                                  HEAD_DIM 0 (+ index 1))
    (nn__vector__pointwise_multiply attention_output query_gates attention_gated)
    (nn__hadamard__rotate attention_gated signs attention_gated_rotated QUERY_WIDTH)
    (project table C_OUTPUT attention_gated attention_gated_rotated mixer_output HIDDEN QUERY_WIDTH)))


;; ── the n-gram embedding, before the attention site of its layer ────────────────────────────────────────────────────
;; the key and the value from the rows the host wrote into `ngram_row`; DeepSeek's gate (σ(sign·√|k̂·q̂/√H|), the norms'
;; gains folded into C_NGRAM_GATE) into the fp32 streams; the gated values exactly — the streams after the gate less
;; before it — normed into the history; their dilated conv over it, silu, added
(defun (ngram table history index)
  (begin
    (nn__hadamard__rotate ngram_row signs ngram_row_rotated HIDDEN)
    (project table C_NGRAM_KEY ngram_row ngram_row_rotated (nn__vector__view ngram_key_value 0 STREAMS_WIDTH)
             STREAMS_WIDTH HIDDEN)
    (project table C_NGRAM_VALUE ngram_row ngram_row_rotated (nn__vector__view ngram_key_value STREAMS_WIDTH HIDDEN)
             HIDDEN HIDDEN)
    (nn__vector__copy (floats streams 0 STREAMS_WIDTH) (floats gate_streams STREAMS_WIDTH STREAMS_WIDTH))
    (nn__vector__engram_gate_fp32 streams ngram_key_value (nth table C_NGRAM_GATE) HIDDEN STREAMS EPSILON)
    (nn__vector__copy (floats streams 0 STREAMS_WIDTH) (floats gate_streams 0 STREAMS_WIDTH))
    (nn__vector__attention_hyper_connection_post_fp32 gate_streams zero_streams mix_difference gated_values
                                                      STREAMS_WIDTH 2)
    (let ((stream 0))
      (while '(< stream STREAMS)
             '(begin (nn__vector__rmsnorm_fp32_fp16_fp16 (floats gated_values (* stream HIDDEN) HIDDEN)
                                                         (nn__vector__view (nth table C_NGRAM_NORM) (* stream HIDDEN)
                                                                           HIDDEN nn__vector__datatype__fp16) EPSILON
                                                         (nn__vector__view history
                                                                           (+ (* index STREAMS_WIDTH) (* stream HIDDEN))
                                                                           HIDDEN nn__vector__datatype__fp16))
                     (set! stream (+ stream 1)))))
    (nn__vector__zero convolution)
    (let ((tap 0))
      (while '(< tap CONVOLUTION_TAPS)
             '(let ((earlier (- index (* (- (- CONVOLUTION_TAPS 1) tap) DILATION))))
                (if (< earlier 0)
                    (type convolution)
                    (begin (nn__vector__pointwise_multiply (nn__vector__view history (* earlier STREAMS_WIDTH)
                                                                             STREAMS_WIDTH nn__vector__datatype__fp16)
                                                           (nn__vector__view (nth table (+ C_NGRAM_TAP tap)) 0
                                                                             STREAMS_WIDTH nn__vector__datatype__fp16)
                                                           convolution_tap)
                           (nn__vector__add convolution convolution_tap convolution)))
                (set! tap (+ tap 1)))))
    (nn__vector__silu_multiply convolution ones convolution_activated)
    (nn__vector__attention_hyper_connection_post_fp32 streams convolution_activated mix_add streams STREAMS_WIDTH 1)))


;; ── the MoE: the router's ten into the handed input, the CPU's routed sum, the card's shared expert beside it ────────
(defun (route table layer)
  (begin (mix_streams table C_EXPERTS_NORM C_EXPERTS_DOWN C_EXPERTS_UP C_EXPERTS_INJECT expert_input expert_injection)
         (nn__hadamard__rotate expert_input signs expert_input_rotated HIDDEN)
         (project table C_ROUTER expert_input expert_input_rotated router_logits EXPERTS HIDDEN)
         (nn__vector__top_k router_logits TOPK picks router_weights)
         (nn__vector__copy expert_input_rotated (nn__vector__view handed_input 0 HIDDEN))
         (nn__vector__copy (nn__vector__view router_weights 0 TOPK) (nn__vector__view handed_input HIDDEN TOPK))))

;; where the experts are read ahead from the disk (AHEAD_NEXT, NN-138): the next layer's router on the same input, its
;; GUESS likeliest, the likeliest first, into `guess` for the CPU to read the first of (▶ qwen4_exp_cpu.lisp)
(defun (guess_next layer)
  (begin (project (nth TABLES (nth AHEAD_NEXT layer)) C_ROUTER expert_input expert_input_rotated next_router_logits
                  EXPERTS HIDDEN)
         (nn__vector__top_k next_router_logits GUESS guess guess_weights)))

;; the shared expert over `input` (and `input_rotated`, it rotated) into `output`, gated by its own sigmoid
(defun (shared_expert table input input_rotated output)
  (begin (project table C_SHARED_GATE input input_rotated shared_gate INTERMEDIATE HIDDEN)
         (project table C_SHARED_UP input input_rotated shared_up INTERMEDIATE HIDDEN)
         (nn__vector__silu_multiply shared_gate shared_up shared_activation)
         (nn__hadamard__rotate shared_activation signs shared_activation_rotated INTERMEDIATE)
         (project table C_SHARED_DOWN shared_activation shared_activation_rotated shared_down HIDDEN INTERMEDIATE)
         (project table C_SHARED_EXPERT_GATE input input_rotated shared_gate_logit 1 HIDDEN)
         (nn__vector__sigmoid (nn__vector__view shared_gate_logit 0 1) (nn__vector__view shared_gate_sigmoid 0 1))
         (nn__vector__scale_by_element shared_down shared_gate_sigmoid 0 output)))

;; the CPU's experts answered as the buffer it computed into (▶ qwen4_exp_cpu.lisp): waited on, and copied from
(defun (close table layer)
  (begin (sys__node_array__set HERE 0 layer)
         (let ((expert_sum (sys__scheduler__add CPU names routed_sum)))
           (shared_expert table expert_input expert_input_rotated shared_output)
           (nn__buffer__copy (sys__answer__wait expert_sum) routed HIDDEN_BYTES))
         (nn__vector__add routed shared_output layer_output)
         (inject layer_output expert_injection)))

;; ⭐ THE EXPERTS OVER TWO SOCKETS (SOCKETS 2, ▶ qwen4_exp_cpu.lisp `socket_activations` `socket_part_sum`): both started
;;   on their activations while the card runs the shared expert, then both on their rows of the routed sum, and the two
;;   halves added here.
;; ⛔ A TOP-LEVEL `if` ANSWERS TRUE ON EITHER ARM: the boot defines it as it defines a `defun` (▶ machine.py `defun`)
(if (eq? SOCKETS 2)
    (defun (close table layer)
      (begin (sys__node_array__set HERE 0 layer)
             (let ((first_up (sys__scheduler__add CPU names socket_activations))
                   (second_up (sys__scheduler__add (+ CPU 1) names socket_activations)))
               (shared_expert table expert_input expert_input_rotated shared_output)
               (sys__answer__wait first_up)
               (sys__answer__wait second_up))
             ;; each socket's rows of the routed sum, answered as its SOCKET_PART_ROUTED
             (let ((first_half (sys__scheduler__add CPU names socket_part_sum))
                   (second_half (sys__scheduler__add (+ CPU 1) names socket_part_sum)))
               (nn__buffer__copy (sys__answer__wait first_half) routed HIDDEN_BYTES)
               (nn__buffer__copy (sys__answer__wait second_half) routed_second HIDDEN_BYTES))
             (nn__vector__add routed routed_second routed)
             (nn__vector__add routed shared_output layer_output)
             (inject layer_output expert_injection)))
    (< 0 1))

;; ⭐ A CARD'S TIER OF THE ROUTED EXPERTS (CARD_TIER, ▶ qwen4_exp.py `card_experts_gb`, as Qwen 3.5's ⑤): the tier's
;;   visit first — the picks the card holds marked, so the CPU, given the handed input as it stands, computes only the
;;   rest beside the card's (▶ qwen4_exp_cpu.lisp `routed_sum_beside_tier`) — then the card's own picks into routed_card
;;   and the shared expert, and the two routed sums added before the shared one
;; ⭐ A's PRODUCTS APART (EXPERTS_APART, ▶ qwen4_exp.py, as inkling2.lisp's): where A's experts are summed over two
;;   workers, each keeps its picks' products apart, a float a pick — the card's in card_products, the CPU's answered as
;;   its own and copied into cpu_products — and the card adds every pick's once, in ascending expert index
;;   (`ai_qwen_3__experts_sum`): the bits the CPU alone gives, whichever worker computed each pick
;;   (src/docs/design/pending/integer_experts.md §2)
;; ⭐ A LAYER WHOSE EVERY PICK THE TIER HOLDS HANDS THE CPU NOTHING: the visit answers how many picks it left the CPU (as
;;   inkling2.lisp's `experts`), and with none the card computes its picks straight into routed — with A's products
;;   apart, into card_products, summed with no other worker's slots. REASONED the same bits as beside the CPU's answer,
;;   which is then all +0: A's sum adds each slot's x + 0 — x, or +0 for a −0 — to an accumulator that starts at +0 and
;;   so is never −0, to which a −0 and a +0 add alike (▶ nn's `nn_base__expert__products_sum_body`); exact's card sum
;;   added to the CPU's +0 is itself, a −0 made +0, a sign the shared expert's term adds away unless it is a zero too.
;;   MEASURED the same logits under both (measurements/2026-12-10_tier_skip_node03.md).
(if CARD_TIER
    (if EXPERTS_APART
        (defun (close table layer)
          (begin (if (< 0 (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products nn__expert_tier
                                              1))
                     (begin (sys__node_array__set HERE 0 layer)
                            (let ((expert_products (sys__scheduler__add CPU names routed_sum_beside_tier)))
                              (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products
                                                  nn__expert_tier)
                              (shared_expert table expert_input expert_input_rotated shared_output)
                              (nn__buffer__copy (sys__answer__wait expert_products) cpu_products PRODUCTS_BYTES))
                            (ai_qwen_3__experts_sum card_products cpu_products picks (nth EXPERTS_TIER layer) routed))
                     (begin (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products
                                                nn__expert_tier)
                            (shared_expert table expert_input expert_input_rotated shared_output)
                            (ai_qwen_3__experts_sum card_products picks (nth EXPERTS_TIER layer) routed)))
                 (nn__vector__add routed shared_output layer_output)
                 (inject layer_output expert_injection)))
        (defun (close table layer)
          (begin (if (< 0 (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card nn__expert_tier
                                              1))
                     (begin (sys__node_array__set HERE 0 layer)
                            (let ((expert_sum (sys__scheduler__add CPU names routed_sum_beside_tier)))
                              (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card
                                                  nn__expert_tier)
                              (shared_expert table expert_input expert_input_rotated shared_output)
                              (nn__buffer__copy (sys__answer__wait expert_sum) routed HIDDEN_BYTES))
                            (nn__vector__add routed routed_card routed))
                     (begin (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed nn__expert_tier)
                            (shared_expert table expert_input expert_input_rotated shared_output)))
                 (nn__vector__add routed shared_output layer_output)
                 (inject layer_output expert_injection))))
    (< 0 1))

;; ⭐ A CARD'S TIER BESIDE TWO SOCKETS (CARD_TIER and SOCKETS 2, NN-306): the tier stitches a promotion whole from both
;;   sockets' parts (▶ qwen4_exp.py `_card_tier`). The visit first, the picks the card holds marked; then both sockets on
;;   their activations, the picks marked left out (▶ qwen4_exp_cpu.lisp `socket_activations`), while the card computes
;;   its own picks into routed_card and the shared expert; then both sockets' rows of the routed sum, the two halves and
;;   the card's added. A layer whose every pick the tier holds hands the sockets nothing. With A's products apart
;;   (EXPERTS_APART): each socket's answer its picks' products of its rows, a float a pick, every other float 0 — the
;;   two added (each float one socket's) into cpu_products, then every pick's once with the card's, in ascending expert
;;   index (`ai_qwen_3__experts_sum`): the bits the CPU alone gives, whichever worker computed each pick.
(if CARD_TIER
    (if (eq? SOCKETS 2)
      (if EXPERTS_APART
        (defun (close table layer)
          (begin (if (< 0 (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products nn__expert_tier 1))
                     (begin (sys__node_array__set HERE 0 layer)
                            (let ((first_up (sys__scheduler__add CPU names socket_activations))
                                  (second_up (sys__scheduler__add (+ CPU 1) names socket_activations)))
                              (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products nn__expert_tier)
                              (shared_expert table expert_input expert_input_rotated shared_output)
                              (sys__answer__wait first_up)
                              (sys__answer__wait second_up))
                            (let ((first_half (sys__scheduler__add CPU names socket_part_sum))
                                  (second_half (sys__scheduler__add (+ CPU 1) names socket_part_sum)))
                              (nn__buffer__copy (sys__answer__wait first_half) cpu_products PRODUCTS_BYTES)
                              (nn__buffer__copy (sys__answer__wait second_half) second_socket_products PRODUCTS_BYTES))
                            (nn__vector__add (floats cpu_products 0 PRODUCTS_FLOATS) (floats second_socket_products 0 PRODUCTS_FLOATS)
                                             (floats cpu_products 0 PRODUCTS_FLOATS))
                            (ai_qwen_3__experts_sum card_products cpu_products picks (nth EXPERTS_TIER layer) routed))
                     (begin (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products nn__expert_tier)
                            (shared_expert table expert_input expert_input_rotated shared_output)
                            (ai_qwen_3__experts_sum card_products picks (nth EXPERTS_TIER layer) routed)))
                 (nn__vector__add routed shared_output layer_output)
                 (inject layer_output expert_injection)))
        (defun (close table layer)
          (begin (if (< 0 (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card nn__expert_tier 1))
                     (begin (sys__node_array__set HERE 0 layer)
                            (let ((first_up (sys__scheduler__add CPU names socket_activations))
                                  (second_up (sys__scheduler__add (+ CPU 1) names socket_activations)))
                              (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card nn__expert_tier)
                              (shared_expert table expert_input expert_input_rotated shared_output)
                              (sys__answer__wait first_up)
                              (sys__answer__wait second_up))
                            (let ((first_half (sys__scheduler__add CPU names socket_part_sum))
                                  (second_half (sys__scheduler__add (+ CPU 1) names socket_part_sum)))
                              (nn__buffer__copy (sys__answer__wait first_half) routed HIDDEN_BYTES)
                              (nn__buffer__copy (sys__answer__wait second_half) routed_second HIDDEN_BYTES))
                            (nn__vector__add routed routed_second routed)
                            (nn__vector__add routed routed_card routed))
                     (begin (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed nn__expert_tier)
                            (shared_expert table expert_input expert_input_rotated shared_output)))
                 (nn__vector__add routed shared_output layer_output)
                 (inject layer_output expert_injection))))
        (< 0 1))
    (< 0 1))

;; ── a layer's front: its n-gram site, its gated residual, its mixer, its router into the handed input ────────────────
;; One procedure for each kind of layer — its mixer, the n-gram site or none, the next layer's experts read ahead or not
;; — and each layer's chosen when the file loads, into FRONTS (▶ the end of the file): a token's layer calls its own
;; front, `((nth FRONTS layer) table layer index)`, and tests nothing about the layer.
(defun (front_deltanet table layer index)
  (begin (mix_streams table C_MIXER_NORM C_MIXER_DOWN C_MIXER_UP C_MIXER_INJECT mixer_input injection)
         (deltanet table (nth DELTANET_STATES layer) (nth CONVOLUTION_WINDOWS layer))
         (inject mixer_output injection)
         (route table layer)))

(defun (front_attention table layer index)
  (begin (mix_streams table C_MIXER_NORM C_MIXER_DOWN C_MIXER_UP C_MIXER_INJECT mixer_input injection)
         (attention table (nth KEY_CACHES layer) (nth VALUE_CACHES layer) (nth INDEXER_KEYS layer)
                    (nth INDEXER_BLOCKS layer) index)
         (inject mixer_output injection)
         (route table layer)))

(defun (front_ngram_deltanet table layer index)
       (begin (ngram table (nth NGRAM_HISTORIES layer) index) (front_deltanet table layer index)))
(defun (front_ngram_attention table layer index)
       (begin (ngram table (nth NGRAM_HISTORIES layer) index) (front_attention table layer index)))

;; a layer whose next layer's experts are read ahead: its own front (PLAIN_FRONTS), then the guess
(defun (front_ahead table layer index) (begin ((nth PLAIN_FRONTS layer) table layer index) (guess_next layer)))

;; ⭐ THE SITES AS ai_qwen_4's VERBS (VERBS, ▶ qwen4_exp.py `verbs`): each the doors its words above launch, in their
;;   order, from one apply — the same bits, without the ranges, the loops and the table reads between them. LAYER_SHAPE
;;   is the shape they read (▶ ai_qwen_4's contracts/objects/layer.cuh); the words stay the reference. The router's verb
;;   queues the handed input's copy of expert_input_rotated before the top-k's wait and writes the weights into the
;;   handed input itself, not `router_weights` — the same values in the handed input; the inject is the rows verb at one
;;   row. The two fronts name the verbs themselves, so a token's front is one procedure of five verbs.
(if VERBS
    (begin
      (defun (mix_streams table norm_cell down_cell up_cell injection_cell into weights_into)
        (ai_qwen_4__gated_pre streams table norm_cell into (if (< 0 injection_cell) weights_into 0) LAYER_SHAPE))
      (defun (inject answer weights) (ai_qwen_4__inject_rows streams answer weights 1 LAYER_SHAPE))
      (defun (route table layer)
        (begin (ai_qwen_4__gated_pre streams table C_EXPERTS_NORM expert_input expert_injection LAYER_SHAPE)
               (ai_qwen_4__route expert_input expert_input_rotated table router_logits picks handed_input TOPK
                                 LAYER_SHAPE)))
      (defun (deltanet table state window)
        (ai_qwen_4__deltanet mixer_input table state window mixer_output LAYER_SHAPE))
      (defun (attention table key_cache value_cache indexer_keys_of_layer indexer_blocks_of_layer index)
             (ai_qwen_4__attention mixer_input table key_cache value_cache indexer_keys_of_layer indexer_blocks_of_layer
                                   index mixer_output LAYER_SHAPE))
      (defun (shared_expert table input input_rotated output)
             (ai_qwen_4__shared input input_rotated table output LAYER_SHAPE))
      (defun (front_deltanet table layer index)
        (begin (ai_qwen_4__gated_pre streams table C_MIXER_NORM mixer_input injection LAYER_SHAPE)
               (ai_qwen_4__deltanet mixer_input table (nth DELTANET_STATES layer) (nth CONVOLUTION_WINDOWS layer)
                                    mixer_output LAYER_SHAPE)
               (ai_qwen_4__inject_rows streams mixer_output injection 1 LAYER_SHAPE)
               (ai_qwen_4__gated_pre streams table C_EXPERTS_NORM expert_input expert_injection LAYER_SHAPE)
               (ai_qwen_4__route expert_input expert_input_rotated table router_logits picks handed_input TOPK
                                 LAYER_SHAPE)))
      (defun (front_attention table layer index)
        (begin (ai_qwen_4__gated_pre streams table C_MIXER_NORM mixer_input injection LAYER_SHAPE)
               (ai_qwen_4__attention mixer_input table (nth KEY_CACHES layer) (nth VALUE_CACHES layer)
                                     (nth INDEXER_KEYS layer) (nth INDEXER_BLOCKS layer) index mixer_output LAYER_SHAPE)
               (ai_qwen_4__inject_rows streams mixer_output injection 1 LAYER_SHAPE)
               (ai_qwen_4__gated_pre streams table C_EXPERTS_NORM expert_input expert_injection LAYER_SHAPE)
               (ai_qwen_4__route expert_input expert_input_rotated table router_logits picks handed_input TOPK
                                 LAYER_SHAPE))))
    (< 0 1))


;; ── every layer, a position: each layer's front, then its close ─────────────────────────────────────────────────────
(defun (layers index)
  (let ((layer 0))
    (while '(< layer RUN)
           '(begin ((nth FRONTS layer) (nth TABLES layer) layer index) (close (nth TABLES layer) layer)
                   (set! layer (+ layer 1))))
    (type streams)))

;; ⭐ A POSITION READS ITS OWN N-GRAM ROWS (▶ nn's `nn__matrix__engram_lookup`, qwen4_exp.py `_ngram_table`): the token's
;;   n-grams after the two in `previous_tokens` hashed, their rows read from the table's file into `ngram_row` for the
;;   n-gram layer, `previous_tokens` moved on — so a position, and a run of them (`generate`), needs nothing of the
;;   host's
;; the token's row of the embedding, un-rotated (Rᵀu = S ⊙ H·u), into every stream
(defun (embed token)
  (begin (nn__vector__convert (nn__vector__matrix_row EMBEDDING token) embedding_row)
         (nn__hadamard__rotate embedding_row ones512 embedding_hadamard HIDDEN)
         (nn__vector__pointwise_multiply embedding_hadamard signs_across_hidden embedded)
         (let ((stream 0))
           (while '(< stream STREAMS)
                  '(begin (nn__vector__convert_fp16_fp32 embedded (floats streams (* stream HIDDEN) HIDDEN))
                          (set! stream (+ stream 1)))))
         (type streams)))

(defun (position token index)
  (begin (nn__matrix__engram_lookup token previous_tokens NGRAM_TABLE ngram_row) (embed token)
         (nn__vector__rope_angles angles index THETA ROTARY) (layers index)))


;; ── a prompt, a chunk of rows at a time: positions `first .. first + count` ──────────────────────────────────────────
;; Each layer takes the whole chunk before the next: every row's mixer and its MoE's before-step a row at a time, in
;; order, as a position runs them (the DeltaNet's state, the cache and the n-gram history filled row after row); then
;; the chunk's router picks into its handed inputs' rows at once, the CPU's routed experts over them once, expert-major
;; (▶ qwen4_exp_cpu.lisp `routed_rows_sum`), while the card runs each row's shared expert; then each row's sum into its
;; streams. A row's streams live in `streams_rows` between its sites and are run in `streams`.
(defun (row_in row)
       (nn__vector__copy (floats streams_rows (* row STREAMS_WIDTH) STREAMS_WIDTH) (floats streams 0 STREAMS_WIDTH)))
(defun (row_out row)
       (nn__vector__copy (floats streams 0 STREAMS_WIDTH) (floats streams_rows (* row STREAMS_WIDTH) STREAMS_WIDTH)))
(defun (row_of buffer row width) (nn__vector__view buffer (* row width) width))

(defun (rows_layer layer first count)
  (let ((table (nth TABLES layer)) (row 0))
    (while '(< row count)
           '(let ((index (+ first row)))
              (row_in row)
              (nn__vector__copy (floats angles_rows (* row ROTARY) ROTARY) (floats angles 0 ROTARY))
              (if (nth NGRAM_AT layer)
                  (begin (nn__vector__copy (row_of ngram_rows row HIDDEN) ngram_row)
                         (ngram table (nth NGRAM_HISTORIES layer) index))
                  (type streams))
              (mix_streams table C_MIXER_NORM C_MIXER_DOWN C_MIXER_UP C_MIXER_INJECT mixer_input injection)
              (if (nth ATTENTION_AT layer)
                  (attention table (nth KEY_CACHES layer) (nth VALUE_CACHES layer) (nth INDEXER_KEYS layer)
                             (nth INDEXER_BLOCKS layer) index)
                  (deltanet table (nth DELTANET_STATES layer) (nth CONVOLUTION_WINDOWS layer)))
              (inject mixer_output injection)
              (mix_streams table C_EXPERTS_NORM C_EXPERTS_DOWN C_EXPERTS_UP C_EXPERTS_INJECT expert_input
                           expert_injection)
              (nn__hadamard__rotate expert_input signs expert_input_rotated HIDDEN)
              (project table C_ROUTER expert_input expert_input_rotated (row_of router_logits_rows row EXPERTS) EXPERTS
                       HIDDEN)
              (nn__vector__copy expert_input_rotated (nn__vector__view handed_inputs (* row HANDED_INPUT_HALVES)
                                                                       HIDDEN))
              (nn__vector__copy expert_input (row_of expert_input_rows row HIDDEN))
              (nn__vector__copy expert_input_rotated (row_of expert_input_rotated_rows row HIDDEN))
              (nn__vector__copy expert_injection (row_of expert_injection_rows row 8))
              (row_out row)
              (set! row (+ row 1))))
    (nn__matrix__top_k (nn__matrix__create_fp16 router_logits_rows count EXPERTS) TOPK handed_inputs
                       HANDED_INPUT_PICKS_AT HANDED_INPUT_WEIGHTS_AT HANDED_INPUT_ROW)
    (sys__node_array__set HERE 0 layer)
    (sys__node_array__set HERE 1 count)
    (let ((expert_sums (sys__scheduler__add CPU names routed_rows_sum)))
      (set! row 0)
      (while '(< row count)
             '(begin (shared_expert table (row_of expert_input_rows row HIDDEN)
                                    (row_of expert_input_rotated_rows row HIDDEN)
                                    (row_of shared_output_rows row HIDDEN))
                     (set! row (+ row 1))))
      (nn__buffer__copy (sys__answer__wait expert_sums) routed_rows (* count HIDDEN_BYTES)))
    (set! row 0)
    (while '(< row count)
           '(begin (row_in row)
                   (nn__vector__add (row_of routed_rows row HIDDEN) (row_of shared_output_rows row HIDDEN) layer_output)
                   (inject layer_output (row_of expert_injection_rows row 8))
                   (row_out row)
                   (set! row (+ row 1))))))

;; the chunk's tokens are in `tokens`, its n-gram rows in `ngram_rows` (▶ qwen4_exp.py `prefill`); its last row's
;; streams are left in `streams` for the head. `card` 1 has each layer's routed experts computed on the card
;; (`rows_layer_card`, PROMPT_CARD), 0 on the CPU (`rows_layer`). Each layer collects what it left: in the manual mode a
;; chunk's 48 layers are one evaluation, and what they let go waits for a collect (▶ sys's
;; `garbage_collection__header.cuh`); in the ordinary mode the collect finds nothing waiting
(defun (prompt_rows first count card)
  (let ((row 0) (layer 0) (on_card (eq? card 1)))
    (while '(< row count)
           '(begin (embed (nth tokens row))
                   (row_out row)
                   (nn__vector__rope_angles (row_of angles_rows row (* 2 ROTARY)) (+ first row) THETA ROTARY)
                   (set! row (+ row 1))))
    (while '(< layer RUN) '(begin (if on_card (rows_layer_card layer first count) (rows_layer layer first count))
                              (sys__garbage_collection__collect)
                              (set! layer (+ layer 1))))
    (row_in (- count 1))
    (type streams)))

;; ⭐ A CHUNK'S ROWS AT ONCE (VERBS, ▶ ai_qwen_4's `*_rows`): each site once over the chunk — its matrices one GEMM over
;;   every row, the DeltaNet's recurrence and the attention walking the rows inside their launches — where the words
;;   above run a row at a time. ROWS_SHAPE is the rows' shape (their scratch, a row's angles in angles_rows, the chunk's
;;   scores, a mix a row). The n-gram layer's site stays a row at a time: its convolution reads the history the rows
;;   before it write. A rows form sums in its own order: it is held to a position at a time's by a bound, not bits (▶
;;   test/src_qwen4_exp_runtime.py).
(if VERBS
    (defun (rows_layer layer first count)
      (let ((table (nth TABLES layer)) (row 0))
        (if (nth NGRAM_AT layer)
            (while '(< row count)
                   '(begin (row_in row)
                           (nn__vector__copy (row_of ngram_rows row HIDDEN) ngram_row)
                           (ngram table (nth NGRAM_HISTORIES layer) (+ first row))
                           (row_out row)
                           (set! row (+ row 1))))
            (type streams))
        (ai_qwen_4__gated_pre_rows streams_rows table C_MIXER_NORM mixer_input_rows injection_rows count ROWS_SHAPE)
        (if (nth ATTENTION_AT layer)
            (ai_qwen_4__attention_rows mixer_input_rows table (nth KEY_CACHES layer) (nth VALUE_CACHES layer)
                                       (nth INDEXER_KEYS layer) (nth INDEXER_BLOCKS layer) first count mixer_output_rows
                                       ROWS_SHAPE)
            (ai_qwen_4__deltanet_rows mixer_input_rows table (nth DELTANET_STATES layer) (nth CONVOLUTION_WINDOWS layer)
                                      mixer_output_rows count ROWS_SHAPE))
        (ai_qwen_4__inject_rows streams_rows mixer_output_rows injection_rows count ROWS_SHAPE)
        (ai_qwen_4__gated_pre_rows streams_rows table C_EXPERTS_NORM expert_input_rows expert_injection_rows count
                                   ROWS_SHAPE)
        (ai_qwen_4__route_rows expert_input_rows expert_input_rotated_rows table router_logits_rows handed_inputs count
                               ROWS_SHAPE)
        (nn__matrix__top_k (nn__matrix__create_fp16 router_logits_rows count EXPERTS) TOPK handed_inputs
                           HANDED_INPUT_PICKS_AT HANDED_INPUT_WEIGHTS_AT HANDED_INPUT_ROW)
        (sys__node_array__set HERE 0 layer)
        (sys__node_array__set HERE 1 count)
        (let ((expert_sums (sys__scheduler__add CPU names routed_rows_sum)))
          (ai_qwen_4__shared_rows expert_input_rows expert_input_rotated_rows table shared_output_rows count ROWS_SHAPE)
          (nn__buffer__copy (sys__answer__wait expert_sums) routed_rows (* count HIDDEN_BYTES)))
        (nn__vector__add (nn__vector__view routed_rows 0 (* count HIDDEN))
                         (nn__vector__view shared_output_rows 0 (* count HIDDEN))
                         (nn__vector__view mixer_output_rows 0 (* count HIDDEN)))
        (ai_qwen_4__inject_rows streams_rows mixer_output_rows expert_injection_rows count ROWS_SHAPE)))
    (< 0 1))

;; ⭐ A PROMPT'S EXPERTS ON ITS OWN CARD (PROMPT_CARD, ▶ qwen4_exp.py `prompt_on`): the chunk's picks noted for the
;;   card's tier — every one the card's: the ones its tier holds (CARD_TIER) computed from it, the rest streamed from
;;   the CPU's memory through the tier's ring a batch ahead of the GEMM (NOTE_STREAM; the threshold past any chunk's
;;   picks of one expert, so none is promoted) — over the rows, into the routed rows, the CPU left to the other cards. A
;;   chunk chooses it or the CPU's `rows_layer` by its length (▶ `prompt_rows`). A card past the first reads its seat's
;;   prompt in its seat's view: its tier, its ring.
(if PROMPT_CARD
    (defun (rows_layer_card layer first count)
      (let ((table (nth TABLES layer)) (row 0))
        (if (nth NGRAM_AT layer)
            (while '(< row count)
                   '(begin (row_in row)
                           (nn__vector__copy (row_of ngram_rows row HIDDEN) ngram_row)
                           (ngram table (nth NGRAM_HISTORIES layer) (+ first row))
                           (row_out row)
                           (set! row (+ row 1))))
            (type streams))
        (ai_qwen_4__gated_pre_rows streams_rows table C_MIXER_NORM mixer_input_rows injection_rows count ROWS_SHAPE)
        (if (nth ATTENTION_AT layer)
            (ai_qwen_4__attention_rows mixer_input_rows table (nth KEY_CACHES layer) (nth VALUE_CACHES layer)
                                       (nth INDEXER_KEYS layer) (nth INDEXER_BLOCKS layer) first count mixer_output_rows
                                       ROWS_SHAPE)
            (ai_qwen_4__deltanet_rows mixer_input_rows table (nth DELTANET_STATES layer) (nth CONVOLUTION_WINDOWS layer)
                                      mixer_output_rows count ROWS_SHAPE))
        (ai_qwen_4__inject_rows streams_rows mixer_output_rows injection_rows count ROWS_SHAPE)
        (ai_qwen_4__gated_pre_rows streams_rows table C_EXPERTS_NORM expert_input_rows expert_injection_rows count
                                   ROWS_SHAPE)
        (ai_qwen_4__route_rows expert_input_rows expert_input_rotated_rows table router_logits_rows handed_inputs count
                               ROWS_SHAPE)
        (nn__matrix__top_k (nn__matrix__create_fp16 router_logits_rows count EXPERTS) TOPK handed_inputs
                           HANDED_INPUT_PICKS_AT HANDED_INPUT_WEIGHTS_AT HANDED_INPUT_ROW)
        (nn__expert_tier__note handed_inputs nn__expert_tier layer count HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT
                               (+ nn__expert_major__vram_promotion_threshold_picks NOTE_STREAM))
        (ai_qwen_3__experts_rows handed_inputs (nth EXPERTS_CARD_ROWS layer) routed_rows count nn__expert_tier)
        (ai_qwen_4__shared_rows expert_input_rows expert_input_rotated_rows table shared_output_rows count ROWS_SHAPE)
        (nn__vector__add (nn__vector__view routed_rows 0 (* count HIDDEN))
                         (nn__vector__view shared_output_rows 0 (* count HIDDEN))
                         (nn__vector__view mixer_output_rows 0 (* count HIDDEN)))
        (ai_qwen_4__inject_rows streams_rows mixer_output_rows expert_injection_rows count ROWS_SHAPE)))
    (< 0 1))


;; ⭐ A PROMPT READ LAYER-MAJOR (STREAM, ▶ qwen4_exp.py `_prompt_slices`, NN-225, as qwen3_5.lisp's and glm5.lisp's): a
;;   slice of chunks held on the card — streams_rows its rows' streams, ngram_rows its n-gram rows, expert_input_rows
;;   expert_input_rotated_rows expert_injection_rows and handed_inputs what a chunk keeps from its router to its close,
;;   routed_rows its routed rows, chunk `chunk`'s angles in (nth ANGLES_ROWS_OF_CHUNK chunk) and read through its shape
;;   (nth ROWS_SHAPES chunk) — and each layer runs once over it: every chunk's front in order (its n-gram site a row at
;;   a time, its gated residual, its mixer, its router), then the layer's experts once over all the slice's rows, every
;;   pick the card's through the tier's ring (NOTE_STREAM), then every chunk's close. An expert crosses to the card once
;;   a slice, where read a chunk at a time it crosses once a chunk, and its GEMMs take the slice's rows; a mixer's
;;   scratch and the attention's scores stay a chunk's. `width` rows a chunk, the slice's last chunk `last_count` of
;;   them.
(if STREAM
    (begin
      ;; chunk `chunk`'s `count` rows of a slice's `buffer`, `halves` a row
      (defun (chunk_rows buffer chunk count halves width)
             (nn__vector__view buffer (* chunk (* width halves)) (* count halves)))
      ;; chunk `chunk`'s tokens, from the slice's row `base`, into streams_rows, and their angles into its own
      (defun (embed_slice first chunk count width)
        (let ((row 0) (base (* chunk width)))
          (while '(< row count)
                 '(begin (embed (nth tokens (+ base row)))
                         (row_out (+ base row))
                         (nn__vector__rope_angles (row_of (nth ANGLES_ROWS_OF_CHUNK chunk) row (* 2 ROTARY))
                                                  (+ first (+ base row)) THETA ROTARY)
                         (set! row (+ row 1))))
          (type streams)))
      ;; layer `layer`'s front for chunk `chunk`: as `rows_layer_card`'s, over the chunk's part of the slice
      (defun (slice_front layer chunk first count width)
        (let ((table (nth TABLES layer)) (shape (nth ROWS_SHAPES chunk)) (row 0) (base (* chunk width))
              (start (+ first (* chunk width)))
              (chunk_streams (chunk_rows streams_rows chunk count (* 2 STREAMS_WIDTH) width))
              (chunk_expert_input (chunk_rows expert_input_rows chunk count HIDDEN width))
              (chunk_expert_input_rotated (chunk_rows expert_input_rotated_rows chunk count HIDDEN width))
              (chunk_expert_injection (chunk_rows expert_injection_rows chunk count 8 width))
              (chunk_handed_inputs (chunk_rows handed_inputs chunk count HANDED_INPUT_HALVES width)))
          (if (nth NGRAM_AT layer)
              (while '(< row count)
                     '(begin (row_in (+ base row))
                             (nn__vector__copy (row_of ngram_rows (+ base row) HIDDEN) ngram_row)
                             (ngram table (nth NGRAM_HISTORIES layer) (+ start row))
                             (row_out (+ base row))
                             (set! row (+ row 1))))
              (type streams))
          (ai_qwen_4__gated_pre_rows chunk_streams table C_MIXER_NORM mixer_input_rows injection_rows count shape)
          (if (nth ATTENTION_AT layer)
              (ai_qwen_4__attention_rows mixer_input_rows table (nth KEY_CACHES layer) (nth VALUE_CACHES layer)
                                         (nth INDEXER_KEYS layer) (nth INDEXER_BLOCKS layer) start count
                                         mixer_output_rows shape)
              (ai_qwen_4__deltanet_rows mixer_input_rows table (nth DELTANET_STATES layer)
                                        (nth CONVOLUTION_WINDOWS layer) mixer_output_rows count shape))
          (ai_qwen_4__inject_rows chunk_streams mixer_output_rows injection_rows count shape)
          (ai_qwen_4__gated_pre_rows chunk_streams table C_EXPERTS_NORM chunk_expert_input
                                     chunk_expert_injection count shape)
          (ai_qwen_4__route_rows chunk_expert_input chunk_expert_input_rotated table router_logits_rows
                                 chunk_handed_inputs count shape)
          (nn__matrix__top_k (nn__matrix__create_fp16 router_logits_rows count EXPERTS) TOPK chunk_handed_inputs
                             HANDED_INPUT_PICKS_AT HANDED_INPUT_WEIGHTS_AT HANDED_INPUT_ROW)))
      ;; layer `layer`'s close for chunk `chunk`: its shared expert, its routed rows and the shared one's into its
      ;; streams
      (defun (slice_close layer chunk count width)
        (let ((table (nth TABLES layer)) (shape (nth ROWS_SHAPES chunk)))
          (ai_qwen_4__shared_rows (chunk_rows expert_input_rows chunk count HIDDEN width)
                                  (chunk_rows expert_input_rotated_rows chunk count HIDDEN width) table
                                  (chunk_rows shared_output_rows chunk count HIDDEN width) count shape)
          (nn__vector__add (chunk_rows routed_rows chunk count HIDDEN width)
                           (chunk_rows shared_output_rows chunk count HIDDEN width)
                           (nn__vector__view mixer_output_rows 0 (* count HIDDEN)))
          (ai_qwen_4__inject_rows (chunk_rows streams_rows chunk count (* 2 STREAMS_WIDTH) width) mixer_output_rows
                                  (chunk_rows expert_injection_rows chunk count 8 width) count shape)))
      (defun (slice_layer layer first chunks last_count width)
        (let ((chunk 0) (slice_rows (+ (* (- chunks 1) width) last_count)))
          (while '(< chunk chunks)
                 '(begin (slice_front layer chunk first (if (eq? chunk (- chunks 1)) last_count width) width)
                         (set! chunk (+ chunk 1))))
          (nn__expert_tier__note handed_inputs nn__expert_tier layer slice_rows HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT
                                 (+ nn__expert_major__vram_promotion_threshold_picks NOTE_STREAM))
          (ai_qwen_3__experts_rows handed_inputs (nth EXPERTS_CARD_ROWS layer) routed_rows slice_rows nn__expert_tier)
          (set! chunk 0)
          (while '(< chunk chunks)
                 '(begin (slice_close layer chunk (if (eq? chunk (- chunks 1)) last_count width) width)
                         (set! chunk (+ chunk 1))))
          (type streams)))
      ;; the slice's tokens are in `tokens`, its n-gram rows in `ngram_rows` (▶ qwen4_exp.py `_prompt_slices`); its last
      ;; row's streams are left in `streams` for the head. Each layer collects what it left, as `prompt_rows`'
      (defun (rows_slice first chunks last_count width)
        (let ((chunk 0) (layer 0))
          (while '(< chunk chunks)
                 '(begin (embed_slice first chunk (if (eq? chunk (- chunks 1)) last_count width) width)
                         (set! chunk (+ chunk 1))))
          (while '(< layer RUN) '(begin (slice_layer layer first chunks last_count width)
                                    (sys__garbage_collection__collect)
                                    (set! layer (+ layer 1))))
          (row_in (+ (* (- chunks 1) width) (- last_count 1)))
          (type streams))))
    (defun (rows_slice first chunks last_count width)               ; no slice: the prompt is read a chunk at a time
      (type streams)))


;; ── the head: the last mixer folds the streams, then the logits ─────────────────────────────────────────────────────
(defun (logits)
  (begin (mix_streams HEAD_TABLE C_MIXER_NORM C_MIXER_DOWN C_MIXER_UP 0 head_input injection)
         (nn__hadamard__rotate head_input signs head_input_rotated HIDDEN)
         (nn__turboquant__gemv HEAD_CODES HEAD_SCALES head_input_rotated logits_h VOCAB HIDDEN HEAD_BITS)))

(defun (head)                                          ; the greedy token
  (begin (logits) (nn__result__argmax logits_h res) (nn__result__read res)))

(defun (head_logits)                                   ; the logits left for a sampler on the host
  (begin (logits) (type streams)))


;; ── a position as a chain of steps, a layer's experts between two ─────────────────────────────────────────────────
;; ⚖ 2026-11-04 *"the program becomes ((attention) (router) (compute_local_gemv) (ask_gemv)) ((get_gemv)
;; (compute_final_layer_part)) so it is simply a self-queuing exercise, removing all custom work"*. A step runs a
;; layer's
;; front, hands the CPU its experts and runs the card's shared expert beside them, and ends continued on the CPU's
;; answer
;; (▶ sys's `sys__scheduler__continue`); the next step, once that answer is filled, closes the layer and runs the next
;; one's front. So the card's block is free while the CPU computes, and whatever else is queued on it — another seat's
;; step — runs meanwhile. Each seat runs in a view of its own (▶ qwen4_exp.py `load`): the program's names bound to that
;; seat's buffers and state, `names` the view the CPU computes its experts in. Its HERE is what its steps carry between
;; them: 0 the layer, 1 the position, 2 how the position ends (▶ `ends`). The last step answers the position's token.
;; One CPU worker: the experts over two sockets run a position whole (`position`).
;; ⛔ A PARAMETER IS A NAME LIKE ANY OTHER, bound while its procedure runs: these are `ending`, as `embedded` is the
;;   embedding's buffer that `embed` reads
(defun (ends ending) (if (eq? ending 1) (head) (begin (if (eq? ending 2) (head_logits) (type streams)) 0)))

(defun (chain_ask table layer)
  (begin (sys__node_array__set HERE 0 layer)
         (let ((expert_sum (sys__scheduler__add CPU names routed_sum)))
           (shared_expert table expert_input expert_input_rotated shared_output)
           (sys__scheduler__continue CARD 0 close_step '(expert_sum)))))

;; continued once the answer is filled, `expert_sum` bound to what it came to: the CPU's buffer
(defun (chain_close)
  (let ((layer (+ (nth HERE 0) 1)))
    (nn__buffer__copy expert_sum routed HIDDEN_BYTES)
    (nn__vector__add routed shared_output layer_output)
    (inject layer_output expert_injection)
    (if (< layer RUN)
        (begin ((nth FRONTS layer) (nth TABLES layer) layer (nth HERE 1)) (chain_ask (nth TABLES layer) layer))
        (ends (nth HERE 2)))))

;; with a card's tier (CARD_TIER, ▶ the tiered `close`): the visit before the CPU is asked, the card's own picks beside
;; it — with A's products apart (EXPERTS_APART), the CPU's answer copied into cpu_products and every pick's added once,
;; the layer the step closes HERE's 0
(if CARD_TIER
    (begin
      ;; the layer's close past its routed sum, and the next layer's front and ask
      (defun (chain_next)
        (let ((layer (+ (nth HERE 0) 1)))
          (nn__vector__add routed shared_output layer_output)
          (inject layer_output expert_injection)
          (if (< layer RUN)
              (begin ((nth FRONTS layer) (nth TABLES layer) layer (nth HERE 1)) (chain_ask (nth TABLES layer) layer))
              (ends (nth HERE 2)))))
      ;; the visit's count of the CPU's picks: none, and the layer closes on the card alone (▶ the tiered `close`)
      (if EXPERTS_APART
          (begin
            (defun (chain_ask table layer)
              (begin (sys__node_array__set HERE 0 layer)
                     (if (< 0 (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products
                                                  nn__expert_tier 1))
                         (let ((expert_products (sys__scheduler__add CPU names routed_sum_beside_tier)))
                           (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products
                                               nn__expert_tier)
                           (shared_expert table expert_input expert_input_rotated shared_output)
                           (sys__scheduler__continue CARD 0 close_step '(expert_products)))
                         (begin (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products
                                                    nn__expert_tier)
                                (shared_expert table expert_input expert_input_rotated shared_output)
                                (ai_qwen_3__experts_sum card_products picks (nth EXPERTS_TIER layer) routed)
                                (sys__scheduler__continue CARD 0 close_card_step)))))
            (defun (chain_close)
              (begin (nn__buffer__copy expert_products cpu_products PRODUCTS_BYTES)
                     (ai_qwen_3__experts_sum card_products cpu_products picks (nth EXPERTS_TIER (nth HERE 0)) routed)
                     (chain_next))))
          (begin
            (defun (chain_ask table layer)
              (begin (sys__node_array__set HERE 0 layer)
                     (if (< 0 (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card
                                                  nn__expert_tier 1))
                         (let ((expert_sum (sys__scheduler__add CPU names routed_sum_beside_tier)))
                           (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card nn__expert_tier)
                           (shared_expert table expert_input expert_input_rotated shared_output)
                           (sys__scheduler__continue CARD 0 close_step '(expert_sum)))
                         (begin (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed nn__expert_tier)
                                (shared_expert table expert_input expert_input_rotated shared_output)
                                (sys__scheduler__continue CARD 0 close_card_step)))))
            (defun (chain_close)
              (begin (nn__buffer__copy expert_sum routed HIDDEN_BYTES)
                     (nn__vector__add routed routed_card routed)
                     (chain_next))))))
    (< 0 1))

;; the position's first step: its token in, its angles, the first layer's front and its experts asked
(defun (chain_position token index ending)
  (begin (sys__node_array__set HERE 1 index)
         (sys__node_array__set HERE 2 ending)
         (nn__matrix__engram_lookup token previous_tokens NGRAM_TABLE ngram_row)
         (embed token)
         (nn__vector__rope_angles angles index THETA ROTARY)
         ((nth FRONTS 0) (nth TABLES 0) 0 index)
         (chain_ask (nth TABLES 0) 0)))

;; what a step continues as: the layer's close and the next one's front — inline, as every step of a seat's (▶
;; qwen4_exp.py `_inline`): it keeps the card's scratch between its verbs (NN-159)
(closure_form close_step (sys__scheduler__compute_inline '(chain_close)))
;; …and a layer whose every pick the card's tier holds: its close past the routed sum (▶ `chain_next`)
(closure_form close_card_step (sys__scheduler__compute_inline '(chain_next)))

;; ⭐ THE EXPERTS A SOCKET EACH (EXPERT_SOCKETS 2, ▶ qwen4_exp.py `experts_sockets`): `close` and the chain's two steps
;;   with both sockets' CPU workers handed the layer — each sums the picks in its share of the experts (▶
;;   qwen4_exp_cpu.lisp `socket_routed_sum`) — the step continued once both answers are filled, and the two sums added;
;;   beside a card's tier, its own picks computed while the CPUs compute theirs, and added after them. With A's products
;;   apart (EXPERTS_APART) each socket answers its picks' products, a float a pick, and the card adds every pick's once
;;   (`sum_socket_products`) — the CPU alone's bits, as beside a tier with one CPU worker.
;; the two sockets' products, and the card's beside a tier, added once in ascending expert index into `routed`: each
;; pick's slot is one worker's and the others' 0, so the two sockets' added first hold every CPU pick's product exactly;
;; a table of the card's for the sum's shape — its tier's, or, with none, its prompt's (a socket each takes PROMPT_CARD)
(defun (sum_socket_products layer)
  (if CARD_TIER
      (begin (nn__vector__add (floats cpu_products 0 PRODUCTS_FLOATS) (floats second_socket_products 0 PRODUCTS_FLOATS)
                              (floats cpu_products 0 PRODUCTS_FLOATS))
             (ai_qwen_3__experts_sum card_products cpu_products picks (nth EXPERTS_TIER layer) routed))
      (ai_qwen_3__experts_sum cpu_products second_socket_products picks (nth EXPERTS_CARD_ROWS layer) routed)))
(if (eq? EXPERT_SOCKETS 2)
    (if EXPERTS_APART
        (defun (close table layer)
          (begin (if CARD_TIER (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products
                                                   nn__expert_tier 1) 0)
                 (sys__node_array__set HERE 0 layer)
                 (let ((first_products (sys__scheduler__add CPU names socket_routed_sum))
                       (second_products (sys__scheduler__add (+ CPU 1) names socket_routed_sum)))
                   (if CARD_TIER (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products
                                                     nn__expert_tier) 0)
                   (shared_expert table expert_input expert_input_rotated shared_output)
                   (nn__buffer__copy (sys__answer__wait first_products) cpu_products PRODUCTS_BYTES)
                   (nn__buffer__copy (sys__answer__wait second_products) second_socket_products PRODUCTS_BYTES))
                 (sum_socket_products layer)
                 (nn__vector__add routed shared_output layer_output)
                 (inject layer_output expert_injection)))
    (defun (close table layer)
      (begin (if CARD_TIER (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card nn__expert_tier
                                               1) 0)
             (sys__node_array__set HERE 0 layer)
             (let ((first_sum (sys__scheduler__add CPU names socket_routed_sum))
                   (second_sum (sys__scheduler__add (+ CPU 1) names socket_routed_sum)))
               (if CARD_TIER (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card
                                                 nn__expert_tier) 0)
               (shared_expert table expert_input expert_input_rotated shared_output)
               (nn__buffer__copy (sys__answer__wait first_sum) routed HIDDEN_BYTES)
               (nn__buffer__copy (sys__answer__wait second_sum) routed_second HIDDEN_BYTES))
             (nn__vector__add routed routed_second routed)
             (if CARD_TIER (nn__vector__add routed routed_card routed) 0)
             (nn__vector__add routed shared_output layer_output)
             (inject layer_output expert_injection))))
    (< 0 1))
(if (eq? EXPERT_SOCKETS 2)
    (if EXPERTS_APART
        (begin
          (defun (chain_ask table layer)
            (begin (if CARD_TIER (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products
                                                     nn__expert_tier 1) 0)
                   (sys__node_array__set HERE 0 layer)
                   (let ((first_products (sys__scheduler__add CPU names socket_routed_sum))
                         (second_products (sys__scheduler__add (+ CPU 1) names socket_routed_sum)))
                     (if CARD_TIER (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) card_products
                                                       nn__expert_tier) 0)
                     (shared_expert table expert_input expert_input_rotated shared_output)
                     (sys__scheduler__continue CARD 0 close_step '(first_products second_products)))))
          (defun (chain_close)
            (let ((layer (+ (nth HERE 0) 1)))
              (nn__buffer__copy first_products cpu_products PRODUCTS_BYTES)
              (nn__buffer__copy second_products second_socket_products PRODUCTS_BYTES)
              (sum_socket_products (nth HERE 0))
              (nn__vector__add routed shared_output layer_output)
              (inject layer_output expert_injection)
              (if (< layer RUN)
                  (begin ((nth FRONTS layer) (nth TABLES layer) layer (nth HERE 1))
                         (chain_ask (nth TABLES layer) layer))
                  (ends (nth HERE 2))))))
    (begin
      (defun (chain_ask table layer)
        (begin (if CARD_TIER (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card
                                                 nn__expert_tier 1) 0)
               (sys__node_array__set HERE 0 layer)
               (let ((first_sum (sys__scheduler__add CPU names socket_routed_sum))
                     (second_sum (sys__scheduler__add (+ CPU 1) names socket_routed_sum)))
                 (if CARD_TIER (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card
                                                   nn__expert_tier) 0)
                 (shared_expert table expert_input expert_input_rotated shared_output)
                 (sys__scheduler__continue CARD 0 close_step '(first_sum second_sum)))))
      (defun (chain_close)
        (let ((layer (+ (nth HERE 0) 1)))
          (nn__buffer__copy first_sum routed HIDDEN_BYTES)
          (nn__buffer__copy second_sum routed_second HIDDEN_BYTES)
          (nn__vector__add routed routed_second routed)
          (if CARD_TIER (nn__vector__add routed routed_card routed) 0)
          (nn__vector__add routed shared_output layer_output)
          (inject layer_output expert_injection)
          (if (< layer RUN)
              (begin ((nth FRONTS layer) (nth TABLES layer) layer (nth HERE 1)) (chain_ask (nth TABLES layer) layer))
              (ends (nth HERE 2)))))))
    (< 0 1))


;; ── ⭐ ONE CONVERSATION OVER A GROUP OF CARDS (GROUPED, ▶ qwen4_exp.py `tensor_parallel`, ⚖ 2026-11-30 ──────────────
;;    *"flash next should be done"*): every card the whole dense model on the same tokens — its own states, caches and
;;    streams, the same to the bit, each card a seat of the one conversation, its steps from a thread of its own — and
;;    the routed experts shared out among the cards: each card's tier its share of a layer's picks (nn's RANKS: the
;;    group's tiers trade what each holds at the visit, and every card makes the same assignment), card 0 alone asking
;;    the CPU for the picks no card holds (ASKS_CPU), and each layer's routed sums the group's sum, so every card's
;;    stream goes on the same. A position runs `position`'s loop, not the chain, whose steps let another seat's run
;;    between them: a group seats one
;;    conversation. These come after every definition they replace. ────────────────────────────────────────────────────
(if GROUPED
    (begin
      ;; ⭐ THE HEADS SPLIT (NN-233, ▶ qwen4_exp.py's `_cut`): a card's mixer is its heads' share of the projection out —
      ;;    a partial sum, the group's sum before the streams take it, in a step, a chunk's rows and a slice's
      (defun (front_deltanet table layer index)
        (begin (ai_qwen_4__gated_pre streams table C_MIXER_NORM mixer_input injection LAYER_SHAPE)
               (ai_qwen_4__deltanet mixer_input table (nth DELTANET_STATES layer) (nth CONVOLUTION_WINDOWS layer)
                                    mixer_output LAYER_SHAPE)
               (nn__vector__partials_reduce GROUP mixer_output mixer_output HIDDEN)
               (ai_qwen_4__inject_rows streams mixer_output injection 1 LAYER_SHAPE)
               (ai_qwen_4__gated_pre streams table C_EXPERTS_NORM expert_input expert_injection LAYER_SHAPE)
               (ai_qwen_4__route expert_input expert_input_rotated table router_logits picks handed_input TOPK
                                 LAYER_SHAPE)))
      (defun (front_attention table layer index)
        (begin (ai_qwen_4__gated_pre streams table C_MIXER_NORM mixer_input injection LAYER_SHAPE)
               (ai_qwen_4__attention mixer_input table (nth KEY_CACHES layer) (nth VALUE_CACHES layer)
                                     (nth INDEXER_KEYS layer) (nth INDEXER_BLOCKS layer) index mixer_output LAYER_SHAPE)
               (nn__vector__partials_reduce GROUP mixer_output mixer_output HIDDEN)
               (ai_qwen_4__inject_rows streams mixer_output injection 1 LAYER_SHAPE)
               (ai_qwen_4__gated_pre streams table C_EXPERTS_NORM expert_input expert_injection LAYER_SHAPE)
               (ai_qwen_4__route expert_input expert_input_rotated table router_logits picks handed_input TOPK
                                 LAYER_SHAPE)))
      (if CARD_TIER
          (defun (close table layer)
            (begin (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card nn__expert_tier 1)
                   (sys__node_array__set HERE 0 layer)
                   (let ((expert_sum (if ASKS_CPU (sys__scheduler__add CPU names routed_sum_beside_tier) 0)))
                     (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER layer) routed_card nn__expert_tier)
                     (shared_expert table expert_input expert_input_rotated shared_output)
                     (if ASKS_CPU
                         (nn__buffer__copy (sys__answer__wait expert_sum) routed HIDDEN_BYTES)
                         (nn__vector__zero routed)))
                   (nn__vector__add routed routed_card routed)
                   (nn__vector__partials_reduce GROUP routed routed HIDDEN)
                   (nn__vector__add routed shared_output layer_output)
                   (inject layer_output expert_injection)))
          (defun (close table layer)
            (begin (sys__node_array__set HERE 0 layer)
                   (let ((expert_sum (if ASKS_CPU (sys__scheduler__add CPU names routed_sum) 0)))
                     (shared_expert table expert_input expert_input_rotated shared_output)
                     (if ASKS_CPU
                         (nn__buffer__copy (sys__answer__wait expert_sum) routed HIDDEN_BYTES)
                         (nn__vector__zero routed)))
                   (nn__vector__partials_reduce GROUP routed routed HIDDEN)
                   (nn__vector__add routed shared_output layer_output)
                   (inject layer_output expert_injection))))
      ;; a chunk the CPU's: card 0 asks it, every card the group's sum of its answer
      (defun (rows_layer layer first count)
        (let ((table (nth TABLES layer)) (row 0))
          (if (nth NGRAM_AT layer)
              (while '(< row count)
                     '(begin (row_in row)
                             (nn__vector__copy (row_of ngram_rows row HIDDEN) ngram_row)
                             (ngram table (nth NGRAM_HISTORIES layer) (+ first row))
                             (row_out row)
                             (set! row (+ row 1))))
              (type streams))
          (ai_qwen_4__gated_pre_rows streams_rows table C_MIXER_NORM mixer_input_rows injection_rows count ROWS_SHAPE)
          (if (nth ATTENTION_AT layer)
              (ai_qwen_4__attention_rows mixer_input_rows table (nth KEY_CACHES layer) (nth VALUE_CACHES layer)
                                         (nth INDEXER_KEYS layer) (nth INDEXER_BLOCKS layer) first count
                                         mixer_output_rows ROWS_SHAPE)
              (ai_qwen_4__deltanet_rows mixer_input_rows table (nth DELTANET_STATES layer)
                                        (nth CONVOLUTION_WINDOWS layer) mixer_output_rows count ROWS_SHAPE))
          (nn__vector__partials_reduce GROUP mixer_output_rows mixer_output_rows (* count HIDDEN))
          (ai_qwen_4__inject_rows streams_rows mixer_output_rows injection_rows count ROWS_SHAPE)
          (ai_qwen_4__gated_pre_rows streams_rows table C_EXPERTS_NORM expert_input_rows expert_injection_rows count
                                     ROWS_SHAPE)
          (ai_qwen_4__route_rows expert_input_rows expert_input_rotated_rows table router_logits_rows handed_inputs
                                 count
                                 ROWS_SHAPE)
          (nn__matrix__top_k (nn__matrix__create_fp16 router_logits_rows count EXPERTS) TOPK handed_inputs
                             HANDED_INPUT_PICKS_AT HANDED_INPUT_WEIGHTS_AT HANDED_INPUT_ROW)
          (sys__node_array__set HERE 0 layer)
          (sys__node_array__set HERE 1 count)
          (let ((expert_sums (if ASKS_CPU (sys__scheduler__add CPU names routed_rows_sum) 0)))
            (ai_qwen_4__shared_rows expert_input_rows expert_input_rotated_rows table shared_output_rows count
                                    ROWS_SHAPE)
            (if ASKS_CPU
                (nn__buffer__copy (sys__answer__wait expert_sums) routed_rows (* count HIDDEN_BYTES))
                (nn__vector__zero routed_rows)))
          (nn__vector__partials_reduce GROUP routed_rows routed_rows (* count HIDDEN))
          (nn__vector__add (nn__vector__view routed_rows 0 (* count HIDDEN))
                           (nn__vector__view shared_output_rows 0 (* count HIDDEN))
                           (nn__vector__view mixer_output_rows 0 (* count HIDDEN)))
          (ai_qwen_4__inject_rows streams_rows mixer_output_rows expert_injection_rows count ROWS_SHAPE)))
      ;; a chunk the cards': each its share of every pick through its ring, the group's sum
      (if PROMPT_CARD
          (defun (rows_layer_card layer first count)
            (let ((table (nth TABLES layer)) (row 0))
              (if (nth NGRAM_AT layer)
                  (while '(< row count)
                         '(begin (row_in row)
                                 (nn__vector__copy (row_of ngram_rows row HIDDEN) ngram_row)
                                 (ngram table (nth NGRAM_HISTORIES layer) (+ first row))
                                 (row_out row)
                                 (set! row (+ row 1))))
                  (type streams))
              (ai_qwen_4__gated_pre_rows streams_rows table C_MIXER_NORM mixer_input_rows injection_rows count
                                         ROWS_SHAPE)
              (if (nth ATTENTION_AT layer)
                  (ai_qwen_4__attention_rows mixer_input_rows table (nth KEY_CACHES layer) (nth VALUE_CACHES layer)
                                             (nth INDEXER_KEYS layer) (nth INDEXER_BLOCKS layer) first count
                                             mixer_output_rows ROWS_SHAPE)
                  (ai_qwen_4__deltanet_rows mixer_input_rows table (nth DELTANET_STATES layer)
                                            (nth CONVOLUTION_WINDOWS layer) mixer_output_rows count ROWS_SHAPE))
              (nn__vector__partials_reduce GROUP mixer_output_rows mixer_output_rows (* count HIDDEN))
              (ai_qwen_4__inject_rows streams_rows mixer_output_rows injection_rows count ROWS_SHAPE)
              (ai_qwen_4__gated_pre_rows streams_rows table C_EXPERTS_NORM expert_input_rows expert_injection_rows count
                                         ROWS_SHAPE)
              (ai_qwen_4__route_rows expert_input_rows expert_input_rotated_rows table router_logits_rows handed_inputs
                                     count
                                     ROWS_SHAPE)
              (nn__matrix__top_k (nn__matrix__create_fp16 router_logits_rows count EXPERTS) TOPK handed_inputs
                                 HANDED_INPUT_PICKS_AT HANDED_INPUT_WEIGHTS_AT HANDED_INPUT_ROW)
              (nn__expert_tier__note handed_inputs nn__expert_tier layer count HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT
                                     (+ nn__expert_major__vram_promotion_threshold_picks NOTE_STREAM))
              (ai_qwen_3__experts_rows handed_inputs (nth EXPERTS_CARD_ROWS layer) routed_rows count nn__expert_tier)
              (nn__vector__partials_reduce GROUP routed_rows routed_rows (* count HIDDEN))
              (ai_qwen_4__shared_rows expert_input_rows expert_input_rotated_rows table shared_output_rows count
                                      ROWS_SHAPE)
              (nn__vector__add (nn__vector__view routed_rows 0 (* count HIDDEN))
                               (nn__vector__view shared_output_rows 0 (* count HIDDEN))
                               (nn__vector__view mixer_output_rows 0 (* count HIDDEN)))
              (ai_qwen_4__inject_rows streams_rows mixer_output_rows expert_injection_rows count ROWS_SHAPE)))
          (< 0 1))
      ;; a slice the cards': each its share of the layer's picks over all the slice's rows, the group's sum
      (if STREAM
          (defun (slice_front layer chunk first count width)
            (let ((table (nth TABLES layer)) (shape (nth ROWS_SHAPES chunk)) (row 0) (base (* chunk width))
                  (start (+ first (* chunk width)))
                  (chunk_streams (chunk_rows streams_rows chunk count (* 2 STREAMS_WIDTH) width))
                  (chunk_expert_input (chunk_rows expert_input_rows chunk count HIDDEN width))
                  (chunk_expert_input_rotated (chunk_rows expert_input_rotated_rows chunk count HIDDEN width))
                  (chunk_expert_injection (chunk_rows expert_injection_rows chunk count 8 width))
                  (chunk_handed_inputs (chunk_rows handed_inputs chunk count HANDED_INPUT_HALVES width)))
              (if (nth NGRAM_AT layer)
                  (while '(< row count)
                         '(begin (row_in (+ base row))
                                 (nn__vector__copy (row_of ngram_rows (+ base row) HIDDEN) ngram_row)
                                 (ngram table (nth NGRAM_HISTORIES layer) (+ start row))
                                 (row_out (+ base row))
                                 (set! row (+ row 1))))
                  (type streams))
              (ai_qwen_4__gated_pre_rows chunk_streams table C_MIXER_NORM mixer_input_rows injection_rows count shape)
              (if (nth ATTENTION_AT layer)
                  (ai_qwen_4__attention_rows mixer_input_rows table (nth KEY_CACHES layer) (nth VALUE_CACHES layer)
                                             (nth INDEXER_KEYS layer) (nth INDEXER_BLOCKS layer) start count
                                             mixer_output_rows shape)
                  (ai_qwen_4__deltanet_rows mixer_input_rows table (nth DELTANET_STATES layer)
                                            (nth CONVOLUTION_WINDOWS layer) mixer_output_rows count shape))
              (nn__vector__partials_reduce GROUP mixer_output_rows mixer_output_rows (* count HIDDEN))
              (ai_qwen_4__inject_rows chunk_streams mixer_output_rows injection_rows count shape)
              (ai_qwen_4__gated_pre_rows chunk_streams table C_EXPERTS_NORM chunk_expert_input
                                         chunk_expert_injection count shape)
              (ai_qwen_4__route_rows chunk_expert_input chunk_expert_input_rotated table router_logits_rows
                                     chunk_handed_inputs count shape)
              (nn__matrix__top_k (nn__matrix__create_fp16 router_logits_rows count EXPERTS) TOPK chunk_handed_inputs
                                 HANDED_INPUT_PICKS_AT HANDED_INPUT_WEIGHTS_AT HANDED_INPUT_ROW)))
          (< 0 1))
      (if STREAM
          (defun (slice_layer layer first chunks last_count width)
            (let ((chunk 0) (slice_rows (+ (* (- chunks 1) width) last_count)))
              (while '(< chunk chunks)
                     '(begin (slice_front layer chunk first (if (eq? chunk (- chunks 1)) last_count width) width)
                             (set! chunk (+ chunk 1))))
              (nn__expert_tier__note handed_inputs nn__expert_tier layer slice_rows HANDED_INPUT_ROW
                                     HANDED_INPUT_PICKS_AT
                                     (+ nn__expert_major__vram_promotion_threshold_picks NOTE_STREAM))
              (ai_qwen_3__experts_rows handed_inputs (nth EXPERTS_CARD_ROWS layer) routed_rows slice_rows
                                       nn__expert_tier)
              (nn__vector__partials_reduce GROUP routed_rows routed_rows (* slice_rows HIDDEN))
              (set! chunk 0)
              (while '(< chunk chunks)
                     '(begin (slice_close layer chunk (if (eq? chunk (- chunks 1)) last_count width) width)
                             (set! chunk (+ chunk 1))))
              (type streams)))
          (< 0 1)))
    (< 0 1))


;; ── each layer's front, chosen when the file loads ──────────────────────────────────────────────────────────────────
;; By the layer's mixer (ATTENTION_AT), the n-gram site (NGRAM_AT) and the read-ahead (AHEAD_NEXT): the procedure itself
;; into PLAIN_FRONTS, and into FRONTS the one a token's layer calls — `front_ahead` where the next layer's experts are
;; read ahead, else the plain one. ⛔ IT COMES LAST: an array holds the procedure a name meant when the array was filled,
;; so a `defun` after this would not reach it.
(if (< 0 RUN)
    (let ((layer 0))
      (while '(< layer RUN)
             '(begin (sys__node_array__set PLAIN_FRONTS layer
                                           (if (nth ATTENTION_AT layer)
                                               (if (nth NGRAM_AT layer) front_ngram_attention front_attention)
                                               (if (nth NGRAM_AT layer) front_ngram_deltanet front_deltanet)))
                     (sys__node_array__set FRONTS layer
                                           (if (< 0 (nth AHEAD_NEXT layer)) front_ahead (nth PLAIN_FRONTS layer)))
                     (set! layer (+ layer 1))))
      (< 0 1))
    (< 0 1))
