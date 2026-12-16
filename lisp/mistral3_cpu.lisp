;; MINISTRAL 3's EMBEDDING ON THE CPU — what the card hands the CPU worker (▶ mistral3.lisp `embed_into`, EMBED_ON_CPU).
;; The table is the CPU worker's (cpu_embedding): a token's row — EMBEDDING_TOKENS' first — decoded into
;; cpu_embedding_row, and a prompt chunk's, EMBEDDING_TOKENS' second the count of PROMPT's tokens, into cpu_embedding_rows,
;; a row each. Each closure form ends with the buffer it decoded into, its answer: the card, waiting on the answer, copies
;; from it and un-rotates the rows.

(worker 1
  (closure_form embedding_of_token
                (let ((token (nth EMBEDDING_TOKENS 0)))
                  (nn__vector__convert (nn__vector__matrix_row cpu_embedding token) cpu_embedding_row)
                  cpu_embedding_row))
  (closure_form embeddings_of_prompt
                (let ((index 0) (offset 0) (count (nth EMBEDDING_TOKENS 1)))
                  (while '(< index count)
                         '(let ((token (nth PROMPT index)))
                            (nn__vector__convert (nn__vector__matrix_row cpu_embedding token) (nn__vector__view cpu_embedding_rows offset HIDDEN))
                            (set! offset (+ offset HIDDEN)) (set! index (+ index 1))))
                  cpu_embedding_rows)))

;; what a CPU block sees: the closure forms, the tables, the prompt's tokens — the closure starter bindings, the
;; bindings as they stand
(closure_starter_bindings names)
