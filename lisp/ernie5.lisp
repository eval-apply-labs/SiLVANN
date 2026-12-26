;; ERNIE 5.5 — `ernie5_5_moe`: 43 layers over four residual streams, each site mixing them in and out by a
;; hyper-connection; an attention over one latent a position — the window's and a pooled latent a group of positions
;; before it, or every seventh layer every position through a head's own key and value rows; 512 experts in a latent of
;; which a position takes 10, beside a shared expert.
;;
;; ⛳ A LAYER'S APPLICATION IS TWO VERBS OF THE MODEL'S PACKAGE AROUND ITS EXPERTS. `before_experts` takes the streams
;; through the attention site and the experts' site up to the router's choice — the handed input and the picks;
;; `after_experts` brings the experts' sum back into the streams. Between them is this program's one decision in a
;; layer: where the experts run — the CPU (▶ ernie5_cpu.lisp). A layer with a dense MLP is one verb. The arithmetic is
;; scripts/ernie55_reference.py's.
;;
;;   the tables      LAYER_TABLES (a layer's weights) · STATE_TABLES (a layer's cache) · WORK (what every layer shares)
;;                   · HEAD — ▶ the package's contracts/objects/layer.cuh
;;   the buffers     streams (four rows of floats) · handed_input picks HERE routed … (▶ ernie5.py `_plan`)


;; ── the experts: this program's choice ──────────────────────────────────────────────────────────────────────────────
;; `before_experts` leaves the handed input — the experts' input in the latent, rotated, then the ten weights — and the picks;
;; the CPU runs the model's experts verb over them and answers the buffer it summed into.
;; ⭐ A CARD'S TIER OF THEM (CARD_TIER, ▶ ernie5.py `card_experts_gb`, as Qwen's and Inkling's): the tier's visit first —
;;   the picks the card holds marked in `picks`, so the CPU, given the handed input as it stands, computes only the rest — then
;;   the card's own into routed_tier while the CPU computes, and the two sums added. The visit says how many picks it
;;   left the CPU: none, and the card computes into `routed` itself, the CPU not given it at all.
;; ⛔ A TOP-LEVEL `if` ANSWERS TRUE ON EITHER ARM: the boot defines it as it defines a `defun` (▶ machine.py `defun`)
;; ⭐ A's PRODUCTS APART (EXPERTS_APART, ▶ ernie5.py): the card's picks' products into routed_tier and the CPU's into its
;;   own, a slot a pick, and the card sums every slot — its own and its copy of the CPU's — in ascending expert index:
;;   the one-worker sum's bits, whichever worker computed each pick (src/docs/design/pending/integer_experts.md §2)
(if CARD_TIER
    (if EXPERTS_APART
        (defun (experts layer_number)
          (if (< 0 (ai_baidu__ernie_5_5__experts handed_input picks (nth EXPERTS_TIER layer_number) routed_tier nn__expert_tier 1))
              (begin (sys__node_array__set HERE 0 layer_number)
                     (let ((expert_products (sys__scheduler__add CPU names experts_closure_form)))
                       (ai_baidu__ernie_5_5__experts handed_input picks (nth EXPERTS_TIER layer_number) routed_tier nn__expert_tier)
                       (nn__buffer__copy (sys__answer__wait expert_products) routed_others PRODUCTS_BYTES))
                     (ai_baidu__ernie_5_5__experts_sum routed_tier routed_others picks (nth EXPERTS_TIER layer_number) routed))
              (begin (ai_baidu__ernie_5_5__experts handed_input picks (nth EXPERTS_TIER layer_number) routed_tier nn__expert_tier)
                     (ai_baidu__ernie_5_5__experts_sum routed_tier picks (nth EXPERTS_TIER layer_number) routed))))
        (defun (experts layer_number)
          (if (< 0 (ai_baidu__ernie_5_5__experts handed_input picks (nth EXPERTS_TIER layer_number) routed_tier nn__expert_tier 1))
              (begin (sys__node_array__set HERE 0 layer_number)
                     (let ((expert_sum (sys__scheduler__add CPU names experts_closure_form)))
                       (ai_baidu__ernie_5_5__experts handed_input picks (nth EXPERTS_TIER layer_number) routed_tier nn__expert_tier)
                       (nn__buffer__copy (sys__answer__wait expert_sum) routed LATENT_BYTES))
                     (nn__vector__add routed routed_tier routed))
              (ai_baidu__ernie_5_5__experts handed_input picks (nth EXPERTS_TIER layer_number) routed nn__expert_tier))))
    (defun (experts layer_number)
      (begin (sys__node_array__set HERE 0 layer_number)
             (let ((expert_sum (sys__scheduler__add CPU names experts_closure_form)))
               (nn__buffer__copy (sys__answer__wait expert_sum) routed LATENT_BYTES)))))


;; ── a layer ─────────────────────────────────────────────────────────────────────────────────────────────────────────
;; `package_layer` is the layer by the package's verbs under a name of its own: where `layer` is written over nn's words
;; (▶ ernie5_words.lisp) a sparse layer that runs its indexer is still this one.
(defun (package_layer layer_number pos)
  (if (eq? (nth ROUTED layer_number) 1)
      (begin (ai_baidu__ernie_5_5__before_experts (nth LAYER_TABLES layer_number) (nth STATE_TABLES layer_number) WORK pos picks)
             (experts layer_number)
             (ai_baidu__ernie_5_5__after_experts (nth LAYER_TABLES layer_number) (nth STATE_TABLES layer_number) WORK routed))
      (ai_baidu__ernie_5_5__dense_layer (nth LAYER_TABLES layer_number) (nth STATE_TABLES layer_number) WORK pos)))

(defun (layer layer_number pos)
  (package_layer layer_number pos))

;; layers `from` up to `to`
(defun (run from to pos)
  (let ((layer_number from))
    (while '(< layer_number to)
           '(begin (layer layer_number pos)
                   (set! layer_number (+ layer_number 1))))
    (type streams)))


;; ── a position ──────────────────────────────────────────────────────────────────────────────────────────────────────
;; the token's row of the embedding, un-rotated (Rᵀu = S ⊙ H·u), into every stream as floats. EMBEDDING is a table in
;; RAM the card reads a row of in place.
(defun (embed tok)
  (begin (nn__vector__convert (nn__vector__matrix_row EMBEDDING tok) embedding_rotated)
         (nn__hadamard__rotate embedding_rotated ones512 embedding_unsigned HIDDEN)
         (nn__vector__pointwise_multiply embedding_unsigned signs_row embedding)
         (let ((stream 0))
           (while '(< stream STREAMS)
                  '(begin (nn__vector__convert_fp16_fp32 embedding (nn__vector__view streams (* stream HIDDEN) HIDDEN nn__vector__datatype__fp32))
                          (set! stream (+ stream 1)))))))

(defun (position tok pos)
  (begin (embed tok)
         (begin0 (run 0 LAYERS pos)
                 (sys__release_defer__release_queue))))     ; a token's deferred holds (▶ sys's `sys__release_defer`)


;; ── a prompt's positions as rows ───────────────────────────────────────────────────────────────────────────────────────
;; A chunk of `row_count` positions from `from_position` (▶ ernie5.py `prefill`), their tokens in PROMPT: each layer once
;; over all of them — the package's rows verbs over the chunk's table WORK_ROWS, a row a position of streams_rows,
;; experts_mix_rows, handed inputs (a handed input and its picks) and shared_rows — and its experts the CPU's rows routine in one
;; hand-off, their sums a row a position of routed_rows; then the last row's streams where a position's verbs and the
;; head read them.
(defun (embed_rows row_count)
  (let ((row 0) (stream 0))
    (while '(< row row_count)
           '(begin (nn__vector__convert (nn__vector__matrix_row EMBEDDING (nth PROMPT row)) embedding_rotated)
                   (nn__hadamard__rotate embedding_rotated ones512 embedding_unsigned HIDDEN)
                   (nn__vector__pointwise_multiply embedding_unsigned signs_row embedding)
                   (set! stream 0)
                   (while '(< stream STREAMS)
                          '(begin (nn__vector__convert_fp16_fp32
                                    embedding (nn__vector__view streams_rows (* (+ (* row STREAMS) stream) HIDDEN) HIDDEN
                                                                nn__vector__datatype__fp32))
                                  (set! stream (+ stream 1))))
                   (set! row (+ row 1))))))

;; A chunk's experts: the CPU given the chunk's handed inputs, its sums a row a position. Beside one card's tier (ROWS_TIER) the
;; chunk's picks are noted for it first — the ones it holds marked held in the handed inputs, which the CPU then leaves, and the
;; experts the chunk picks most promoted past the threshold the boot measured — and the card computes its share while the
;; CPU computes its own. With A's products apart (EXPERTS_APART) each answers a slot a row's pick, and the card sums
;; each row's in ascending expert index; else the two sums are added.
(defun (experts_rows layer_number row_count)
  (begin (if ROWS_TIER
             (nn__expert_tier__note handed_inputs nn__expert_tier layer_number row_count HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT
                                    nn__expert_major__vram_promotion_threshold_picks)
             0)
         (sys__node_array__set HERE 0 layer_number)
         (sys__node_array__set HERE 1 row_count)
         ;; waited for without a bound: a chunk's experts read from a file can outlast `sys__answer__wait`'s wait
         (let ((expert_sums (sys__scheduler__add CPU names experts_rows_closure_form)))
           (if ROWS_TIER
               (ai_baidu__ernie_5_5__experts_rows handed_inputs row_count (nth EXPERTS_TIER layer_number) routed_rows_tier nn__expert_tier)
               0)
           (while '(eq? (sys__answer__ready expert_sums) (< 1 0)) '(< 0 1))
           (if EXPERTS_APART
               (nn__buffer__copy (sys__answer__wait expert_sums) routed_rows_others (* row_count PRODUCTS_ROW_BYTES))
               (nn__buffer__copy (sys__answer__wait expert_sums) routed_rows (* row_count LATENT_BYTES))))
         (if EXPERTS_APART
             (ai_baidu__ernie_5_5__experts_rows_sum routed_rows_tier routed_rows_others row_count
                                                    (nth EXPERTS_TIER layer_number) routed_rows)
             (if ROWS_TIER
                 (nn__vector__add (nn__vector__view routed_rows 0 (* row_count LATENT))
                                  (nn__vector__view routed_rows_tier 0 (* row_count LATENT))
                                  (nn__vector__view routed_rows 0 (* row_count LATENT)))
                 0))))

(defun (package_layer_rows layer_number from_position row_count)
  (if (eq? (nth ROUTED layer_number) 1)
      (begin (ai_baidu__ernie_5_5__before_experts_rows (nth LAYER_TABLES layer_number) (nth STATE_TABLES layer_number)
                                                       WORK_ROWS from_position row_count)
             (experts_rows layer_number row_count)
             (ai_baidu__ernie_5_5__after_experts_rows (nth LAYER_TABLES layer_number) (nth STATE_TABLES layer_number)
                                                      WORK_ROWS routed_rows row_count))
      (ai_baidu__ernie_5_5__dense_layer_rows (nth LAYER_TABLES layer_number) (nth STATE_TABLES layer_number) WORK_ROWS
                                             from_position row_count)))

(defun (layer_rows layer_number from_position row_count)
  (package_layer_rows layer_number from_position row_count))

(defun (rows from_position row_count)
  (let ((layer_number 0))
    (embed_rows row_count)
    (while '(< layer_number LAYERS)
           '(begin (layer_rows layer_number from_position row_count)
                   (set! layer_number (+ layer_number 1))))
    (sys__release_defer__release_queue)                ; a chunk's deferred holds
    (nn__vector__copy (nn__vector__view streams_rows (* (* (- row_count 1) STREAMS) HIDDEN) (* STREAMS HIDDEN)
                                        nn__vector__datatype__fp32)
                      streams)))



;; ── a prompt read layer-major: a slice of chunks, every layer once over all of it ──────────────────────────────────
;; With STREAM (▶ ernie5.py `_prefill_streamed`) a slice of chunks is held on the card — STREAMS_S its rows' streams,
;; HANDED_INPUTS_S their handed inputs, ROUTED_S the experts' sums, and a chunk's WORK_SLICE table its rows of them — and each layer runs
;; once over it: every chunk's verb before the experts in order, then the layer's experts once over all the slice's rows
;; on the card, streamed through the tier's ring (a note with NOTE_STREAM: every pick the card's, the ones picked the
;; line's times or more into the tier first), then every chunk's verb after them in order. `w` rows a chunk, the
;; slice's `k` chunks, its last `last_n` rows.
(if STREAM
    (begin
      ;; a chunk's `n` tokens, PROMPT's first `n`, into the slice from its row `row`, as `embed_rows` makes a chunk's
      (defun (embed_slice row n)
        (let ((chunk_row 0) (stream 0))
          (while '(< chunk_row n)
                 '(begin (nn__vector__convert (nn__vector__matrix_row EMBEDDING (nth PROMPT chunk_row)) embedding_rotated)
                         (nn__hadamard__rotate embedding_rotated ones512 embedding_unsigned HIDDEN)
                         (nn__vector__pointwise_multiply embedding_unsigned signs_row embedding)
                         (set! stream 0)
                         (while '(< stream STREAMS)
                                '(begin (nn__vector__convert_fp16_fp32
                                          embedding (nn__vector__view STREAMS_S (* (+ (* (+ row chunk_row) STREAMS) stream) HIDDEN)
                                                                      HIDDEN nn__vector__datatype__fp32))
                                        (set! stream (+ stream 1))))
                         (set! chunk_row (+ chunk_row 1))))
          (type STREAMS_S)))
      (defun (slice_layer layer_number first k last_n w)
        (let ((c 0) (n w) (all (+ (* (- k 1) w) last_n)))
          (if (eq? (nth ROUTED layer_number) 1)
              (begin
                (while '(< c k)
                       '(begin (set! n (if (eq? c (- k 1)) last_n w))
                               (ai_baidu__ernie_5_5__before_experts_rows (nth LAYER_TABLES layer_number)
                                                                         (nth STATE_TABLES layer_number)
                                                                         (nth WORK_SLICE c) (+ first (* c w)) n)
                               (set! c (+ c 1))))
                (nn__expert_tier__note HANDED_INPUTS_S nn__expert_tier layer_number all HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT
                                       (+ nn__expert_major__vram_promotion_threshold_picks NOTE_STREAM))
                (ai_baidu__ernie_5_5__experts_rows HANDED_INPUTS_S all (nth EXPERTS_SLICE layer_number) ROUTED_S nn__expert_tier)
                (set! c 0)
                (while '(< c k)
                       '(begin (set! n (if (eq? c (- k 1)) last_n w))
                               (ai_baidu__ernie_5_5__after_experts_rows (nth LAYER_TABLES layer_number)
                                                                        (nth STATE_TABLES layer_number) (nth WORK_SLICE c)
                                                                        (nn__vector__view ROUTED_S (* c (* w LATENT)) (* n LATENT))
                                                                        n)
                               (set! c (+ c 1)))))
              (while '(< c k)
                     '(begin (set! n (if (eq? c (- k 1)) last_n w))
                             (ai_baidu__ernie_5_5__dense_layer_rows (nth LAYER_TABLES layer_number)
                                                                    (nth STATE_TABLES layer_number)
                                                                    (nth WORK_SLICE c) (+ first (* c w)) n)
                             (set! c (+ c 1)))))
          (type STREAMS_S)))
      (defun (rows_slice first k last_n w)
        (let ((layer_number 0) (all (+ (* (- k 1) w) last_n)))
          (while '(< layer_number LAYERS)
                 '(begin (slice_layer layer_number first k last_n w)
                         (set! layer_number (+ layer_number 1))))
          (nn__vector__copy (nn__vector__view STREAMS_S (* (* (- all 1) STREAMS) HIDDEN) (* STREAMS HIDDEN)
                                              nn__vector__datatype__fp32)
                            streams))))
    (defun (rows_slice first k last_n w)               ; no slice: the prompt is read a chunk at a time
      (type streams)))

;; ── the head ────────────────────────────────────────────────────────────────────────────────────────────────────────
;; the streams collapsed by the head's own mix, normed, through the vocabulary's matrix, each logit bent by multimax —
;; as the model gives them: what a sampler draws from (▶ sampling.lisp)
(defun (logits)
  (ai_baidu__ernie_5_5__head WORK HEAD logits_h))

(defun (head)                                          ; the greedy token
  (begin (logits) (nn__result__argmax logits_h res) (nn__result__read res)))

(defun (head_logits)                                   ; the logits left for a sampler on the host
  (begin (logits) (type streams)))
