;; MINISTRAL 3 — Mistral's dense models (the 14B; the 8B and 3B are the same shape), as nn's own words.
;;
;; A layer is grouped-query attention and a SwiGLU MLP, each behind an RMS norm with a plain gain: no package of its own.
;; A token is `(begin (position token index) (head))` — llm_base's `position` over this file's `decode` (▶
;; lisp/llm_base.lisp): its row of the embedding, a table in RAM the card reads in place,
;; its angles a row of two tables the boot writes (▶ mistral3.py: YaRN's frequencies and Llama 4's query scale are worked
;; out there, the scale folded into the queries' table), and every layer — and an answer is `(generate token index count …)`
;; (▶ generate.lisp), that a token at a time until an end token, on the card. A prompt runs as rows, each layer once over a
;; chunk of them, nn's attention and MLP words: `(begin (embed_rows count) (rows first count))`.
;;
;; The keys and values are kept in TurboQuant's 8 bits from the first position (⚖ 2026-12-08 NN-262), turned a head at a
;; time: a score is a query against a key's row as stored, and a mix of the values' rows comes out turned, to be turned
;; back once — nothing is decoded.
;;
;; What the boot binds before this file is read (▶ mistral3.py `_bindings`, or mistral3_load.lisp's `(load)` where the
;; program stands the model up — `boot` "program"):
;;   the shape       HIDDEN INTERMEDIATE EPSILON VOCAB RUN Q_HEADS KV_HEADS HEAD_DIM Q_WIDTH KV_WIDTH HIDDEN_BYTES
;;                   EMBEDDING — the embedding table in RAM, a TurboQuant matrix of VOCAB rows · HEAD_CODES HEAD_SCALES
;;                   HEAD_BITS — the head's matrix
;;                   QUERY_ANGLES KEY_ANGLES ANGLES_ROW_HALVES — a position's cosines then sines, fp32, a row a position:
;;                   the queries', with their scale in them, and the keys'; a row's length in halves
;;                   KV_TYPE KEYS_AT VALUES_AT KV_SCALES_AT — the cache (▶ below)
;;                   Q_BITS K_BITS V_BITS O_BITS GATE_BITS UP_BITS DOWN_BITS — a matrix's width, the same in every layer
;;                   OUT STOP STOPS SEEN — `generate`'s (▶ generate.lisp) · EMBED_ON_CPU CARD CPU, and EMBEDDING_TOKENS
;;                   where the CPU worker holds the table: the token whose row it decodes, a prompt chunk's count
;;   the settings    MLP_WORDS — true where the pack keeps one of the MLP's matrices in halves
;;   a layer each    arrays indexed by the layer's place in RUN: LAYER (its number in the model), INPUT_NORM, POST_NORM,
;;                   each matrix's two planes — Q_CODES Q_SCALES, K_…, V_…, O_…, GATE_…, UP_…, DOWN_… — MLP (its MLP's
;;                   table, nn's) and, where a prompt runs as rows, ATTENTION (its attention's table, nn's)
;;   the buffers     residual residual_attended — the residual stream, and it with the attention added
;;                   normed normed_rotated projected — a norm's output, rotated as the pack rotated a matrix's columns,
;;                   and a projection's output before it is added
;;                   queries keys values queries_turned answers_turned answers answers_rotated attention_scores
;;                   attention_residual — the attention's; the matrices queries_by_head queries_by_head_turned keys_by_head
;;                   values_by_head answers_by_head_turned answers_by_head over them, a head a row
;;                   gate up activation_rotated — the MLP's · embedding_row embedding_hadamard — a token's row, decoded
;;                   and half turned back · final_norm final_normed final_normed_rotated — the head's
;;                   signs ones signs_across_hidden zeros — the pack's rotation, and constants
;;                   logits_h res — the logits and a result, read by the sampler (▶ sampling.lisp) and the boot
;;                   residual_rows residual_attended_rows PROMPT — a chunk's rows and its tokens


;; output = W·input for one of a layer's matrices, its input rotated as the pack rotated its columns; a matrix kept in
;; halves multiplied as it is
(defun (project codes scales bits input output rows columns)
  (if (eq? bits 16)
      (nn__expert__multiply_fp16 codes input output rows columns)
      (nn__turboquant__gemv codes scales input output rows columns bits)))


;; ── the cache ───────────────────────────────────────────────────────────────────────────────────────────────────────
;; a layer's slot: its keys in its up half, from byte KEYS_AT, its values in its down half, from byte VALUES_AT — which of
;; the two a procedure reads is `keys_or_values`, the byte its part begins at. Each a tq8 matrix of a row a position and
;; key-value head — row `position · KV_HEADS + head`, a key's or a value's HEAD_DIM codes — and the rows' scales from
;; KV_SCALES_AT on, each row turned as nn's conversions turn a row of HEAD_DIM
(defun (cache_codes layer_number keys_or_values positions)       ; the codes of positions `0 .. positions`
  (nn__element_cache__view layer_number KV_TYPE 0 keys_or_values (* positions KV_WIDTH)))

(defun (cache_scales layer_number keys_or_values positions)      ; and their rows' scales
  (nn__element_cache__view layer_number KV_TYPE 0 (+ keys_or_values KV_SCALES_AT) (* positions KV_HEADS 2)))

(defun (position_rows layer_number keys_or_values position)      ; a position's rows, a head each, as a tq8 matrix
  (nn__matrix__create_turboquant
    (nn__element_cache__view layer_number KV_TYPE 0 (+ keys_or_values (* position KV_WIDTH)) KV_WIDTH)
    (nn__element_cache__view layer_number KV_TYPE 0 (+ keys_or_values KV_SCALES_AT (* position KV_HEADS 2)) (* KV_HEADS 2))
    KV_HEADS HEAD_DIM nn__matrix__datatype__tq8))

;; a position's keys and values, every head's row turned and encoded into the cache's rows of `position`
(defun (cache_write layer_number position)
  (begin (nn__matrix__convert keys_by_head (position_rows layer_number KEYS_AT position))
         (nn__matrix__convert values_by_head (position_rows layer_number VALUES_AT position))
         (type residual)))

;; every query head over positions `0 .. positions`: the queries turned a head at a time as the keys were, each head's
;; scores and their softmax against the keys' rows and the values' rows mixed by them — nn's attention over TurboQuant
;; rows, a launch for every head — then finished and turned back into `answers`
(defun (attend layer_number positions)
  (begin (nn__matrix__convert queries_by_head queries_by_head_turned)
         (nn__vector__attention_residual_tq queries_turned
                                            (cache_codes layer_number KEYS_AT positions) (cache_scales layer_number KEYS_AT positions)
                                            (cache_codes layer_number VALUES_AT positions) (cache_scales layer_number VALUES_AT positions)
                                            attention_scores attention_residual Q_HEADS KV_HEADS HEAD_DIM 8 positions)
         (nn__vector__attention_finish attention_residual answers_turned Q_HEADS HEAD_DIM)
         (nn__matrix__convert answers_by_head_turned answers_by_head)
         (type residual)))


;; ── the token's row of the embedding, un-rotated (Rᵀu = S ⊙ H·u), into the residual ───────────────────────────────
;; EMBEDDING is a matrix in RAM the card reads a row of in place, `(nn__vector__matrix_row EMBEDDING token)` — its codes
;; and its scale, a TurboQuant vector decoded with `nn__vector__convert` — only a row crosses. With EMBED_ON_CPU the table
;; is the CPU worker's (cpu_embedding) and the CPU decodes the row (▶ mistral3_cpu.lisp `embedding_of_token`), the card
;; copying it across: where the card's family keeps mapped RAM as a copy of its own, the table neither crosses nor takes
;; the card's room.
(if EMBED_ON_CPU
    (defun (embed_into token into)
      (begin (sys__node_array__set EMBEDDING_TOKENS 0 token)
             (let ((answer (sys__scheduler__add CPU names embedding_of_token)))        ; the CPU's cpu_embedding_row
               (nn__buffer__copy (sys__answer__wait answer) embedding_row HIDDEN_BYTES))
             (nn__hadamard__rotate embedding_row ones embedding_hadamard HIDDEN)
             (nn__vector__pointwise_multiply embedding_hadamard signs_across_hidden into)
             (type residual)))
    (defun (embed_into token into)
      (begin (nn__vector__convert (nn__vector__matrix_row EMBEDDING token) embedding_row)
             (nn__hadamard__rotate embedding_row ones embedding_hadamard HIDDEN)
             (nn__vector__pointwise_multiply embedding_hadamard signs_across_hidden into)
             (type residual))))

(defun (embed token)
  (embed_into token residual))

;; a prompt's `count` tokens, PROMPT's first `count`, a row of residual_rows each — with the table the CPU's, its rows in
;; one hand-off (▶ mistral3_cpu.lisp `embeddings_of_prompt`) and one copy into residual_attended_rows, free until the
;; layers, then each row un-rotated into residual_rows
(if EMBED_ON_CPU
    (defun (embed_rows count)
      (let ((index 0) (offset 0))
        (sys__node_array__set EMBEDDING_TOKENS 1 count)
        (let ((answer (sys__scheduler__add CPU names embeddings_of_prompt)))          ; the CPU's cpu_embedding_rows
          (nn__buffer__copy (sys__answer__wait answer) residual_attended_rows (* count HIDDEN_BYTES)))
        (while '(< index count)
               '(begin (nn__hadamard__rotate (nn__vector__view residual_attended_rows offset HIDDEN) ones embedding_hadamard HIDDEN)
                       (nn__vector__pointwise_multiply embedding_hadamard signs_across_hidden
                                                       (nn__vector__view residual_rows offset HIDDEN))
                       (set! offset (+ offset HIDDEN)) (set! index (+ index 1))))
        (type residual_rows)))
    (defun (embed_rows count)
      (let ((index 0) (offset 0))
        (while '(< index count)
               '(begin (embed_into (nth PROMPT index) (nn__vector__view residual_rows offset HIDDEN))
                       (set! offset (+ offset HIDDEN)) (set! index (+ index 1))))
        (type residual_rows))))


;; ── a layer: its attention, then its MLP ────────────────────────────────────────────────────────────────────────────
;; the attention, from the residual into residual_attended: the norm; the queries, keys and values; RoPE on the queries
;; (their angles carry the queries' scale) and on the keys; the keys and values into the cache's rows of `position`;
;; every query head over positions `0 .. position`; the answers through the output projection, added to the residual
(defun (attention layer position query_angles key_angles)
  (let ((layer_number (nth LAYER layer)))
    (nn__vector__rmsnorm residual (nth INPUT_NORM layer) EPSILON normed)
    (nn__hadamard__rotate normed signs normed_rotated HIDDEN)
    (project (nth Q_CODES layer) (nth Q_SCALES layer) Q_BITS normed_rotated queries Q_WIDTH HIDDEN)
    (project (nth K_CODES layer) (nth K_SCALES layer) K_BITS normed_rotated keys KV_WIDTH HIDDEN)
    (project (nth V_CODES layer) (nth V_SCALES layer) V_BITS normed_rotated values KV_WIDTH HIDDEN)
    (nn__vector__rope_apply queries query_angles queries Q_HEADS HEAD_DIM)
    (nn__vector__rope_apply keys key_angles keys KV_HEADS HEAD_DIM)
    (cache_write layer_number position)
    (attend layer_number (+ position 1))
    (nn__hadamard__rotate answers signs answers_rotated Q_WIDTH)
    (project (nth O_CODES layer) (nth O_SCALES layer) O_BITS answers_rotated projected HIDDEN Q_WIDTH)
    (nn__vector__add residual projected residual_attended)))

;; the MLP, from residual_attended into the residual: nn's word over the layer's table — the norm, the gate and the up in
;; one launch, the residual added in the down's — or, where the pack keeps one of its matrices in halves, nn's words one
;; at a time
(if MLP_WORDS
    (defun (mlp layer)
      (begin (nn__vector__rmsnorm residual_attended (nth POST_NORM layer) EPSILON normed)
             (nn__hadamard__rotate normed signs normed_rotated HIDDEN)
             (project (nth GATE_CODES layer) (nth GATE_SCALES layer) GATE_BITS normed_rotated gate INTERMEDIATE HIDDEN)
             (project (nth UP_CODES layer) (nth UP_SCALES layer) UP_BITS normed_rotated up INTERMEDIATE HIDDEN)
             (nn__vector__silu_multiply gate up gate)
             (nn__hadamard__rotate gate signs activation_rotated INTERMEDIATE)
             (project (nth DOWN_CODES layer) (nth DOWN_SCALES layer) DOWN_BITS activation_rotated projected HIDDEN INTERMEDIATE)
             (nn__vector__add residual_attended projected residual)))
    (defun (mlp layer)
      (nn__vector__mlp residual_attended (nth MLP layer) residual)))

;; every layer this machine runs, for the token at `position`
(defun (layers position query_angles key_angles)
  (let ((layer 0))
    (while '(< layer RUN)
           '(begin (attention layer position query_angles key_angles)
                   (mlp layer)
                   (set! layer (+ layer 1))))
    (type residual)))

;; a prompt's rows `first .. first + count`, PROMPT's tokens embedded in residual_rows: each layer once over all of them —
;; nn's attention word, its keys and values into the cache at their positions, then nn's MLP word — the rows back in
;; residual_rows — llm_base's `decode_rows`, whose `rows` releases the chunk's deferred holds after it (▶ lisp/llm_base.lisp)
(defun (decode_rows first count)
  (let ((layer 0))
    (while '(< layer RUN)
           '(begin (nn__matrix__attention_layer residual_rows (nth ATTENTION layer) first residual_attended_rows count)
                   (nn__matrix__mlp residual_attended_rows (nth MLP layer) residual_rows count)
                   (set! layer (+ layer 1))))
    (type residual_rows)))

;; a position's angles: its row of a table of cosines then sines
(defun (angles table index)
  (nn__vector__view table (* index ANGLES_ROW_HALVES) ANGLES_ROW_HALVES))

;; a token at position `index`: its embedding, then every layer — its keys and values the cache's rows of `index` —
;; llm_base's `decode`, whose `position` releases the token's deferred holds after it (▶ lisp/llm_base.lisp)
(defun (decode token index)
  (begin (embed token)
         (layers index (angles QUERY_ANGLES index) (angles KEY_ANGLES index))))


;; ── the head ────────────────────────────────────────────────────────────────────────────────────────────────────────
(defun (logits)
  (begin (nn__vector__rmsnorm residual final_norm EPSILON final_normed)
         (nn__hadamard__rotate final_normed signs final_normed_rotated HIDDEN)
         (nn__turboquant__gemv HEAD_CODES HEAD_SCALES final_normed_rotated logits_h VOCAB HIDDEN HEAD_BITS)))

(defun (head)
  (begin (logits) (nn__result__argmax logits_h res) (nn__result__read res)))

(defun (head_logits)
  (begin (logits) (type residual)))
