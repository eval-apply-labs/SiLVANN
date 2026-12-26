;; LLM_BASE — what every language model's program shares: a token and a prompt's chunk run through the hooks the model's
;; program defines, and the answer a token at a time.
;;
;; ⚖ 2026-12-23 "a model developer imports llm_base, defines what decode and attention are and then calls run_model and
;; everything else is handled in lisp" · "yes llm_base in v4 … we might have to figure out what are the interface methods
;; required by llm_base, but those will appear once we are in the middle of the work". Inversion of control by late
;; binding: this file is read after the model's own (▶ qwen3_5.py `_procedures`) and calls its procedures by name, so a
;; file read after it — a group's, a picture's — redefines a hook and is called in its place.
;;
;; The hooks a model's program defines:
;;   (decode tok pos)          a token at its position through the model: its embedding, its angles, every layer this
;;                             machine runs — a layer its attention (Qwen's `mixer`) and its MLP — answering its residual
;;   (decode_rows first n)     a prompt's chunk of `n` rows from `first`, its rows' embeddings already in place
;;   (head)                    the greedy token after a position; `head_sample` the drawn one (▶ sampling.lisp)
;; and the two this file defines and a program may redefine:
;;   (after_token)             after every token: the card's verbs' deferred holds released (`sys__release_defer`) — the
;;                             lent tier's retire belongs here too, once it is a program's (M4)
;;   (after_chunk)             after every chunk of a prompt, the same
;; What it answers: `position` and `rows`, which the runtime and generate.lisp call, and `run_model`.

;; after a token, and after a prompt's chunk: the card's verbs' operands held until the card passed them, released
(defun (after_token)
  (sys__release_defer__release_queue))

(defun (after_chunk)
  (sys__release_defer__release_queue))

;; a token at its position: the model's `decode`, then `after_token`; answers what `decode` answered
(defun (position tok pos)
  (let ((answer (decode tok pos)))
    (after_token)
    answer))

;; a prompt's chunk: the model's `decode_rows`, then `after_chunk`; answers what `decode_rows` answered
(defun (rows first n)
  (let ((answer (decode_rows first n)))
    (after_chunk)
    answer))

;; an answer from `tok` at `pos`, up to `n` tokens into OUT, each the next one's input — generate.lisp's loop, a token
;; each through `position` and the head (▶ generate.lisp `generate`: `draw` the card's sampler or the greedy token,
;; `reads` the penalty's ring, `slot` its place, then the sampler's settings); answers how many it made
(defun (run_model tok pos n draw reads slot penalty inv_t k top_p seed)
  (generate tok pos n draw reads slot penalty inv_t k top_p seed))
