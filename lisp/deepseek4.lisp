;; DEEPSEEK-V4 — hyper-connected streams, compressed and windowed attention, the n-gram memory, routed experts on the CPU.
;;
;; A token is `(begin (position tok pos) (head))`: its row of the embedding into every stream, then every layer this machine
;; runs. A layer is ai_deepseek_4's sites over its tables: the n-gram memory where the layer has it, the attention site,
;; the router, then the routed experts — each CPU socket its part of every picked expert, a card's own experts or its tier
;; beside them — the shared expert on the card meanwhile, and the close. A prompt runs as rows: `(rows_chunk first n)`, each
;; layer once over a chunk; with a streamed slice `(rows_slice first k last_n w)`, each layer once over k chunks. Two seats
;; step as chains (`chain_position`). An answer is `generate` (▶ generate.lisp). One card's program: a tensor-parallel
;; group's is composed by deepseek4.py.
;;
;; What the boot binds before this file is read (▶ deepseek4.py `_program_bindings`):
;;   the shape       HIDDEN HIDDEN_BYTES MULT EPSILON VOCAB RUN · HEAD_CODES HEAD_SCALES HEAD_BITS · EMBEDDING
;;                   HANDED_INPUT_BYTES (a position's handed input to a socket) HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT (a row's, its picks' place)
;;                   STREAM_FLOATS STREAM_HALVES (a row of the streams) MIX_HALVES (a row of a mix) ENGRAM_WIDTH
;;   the settings    EMBED_ON_CPU CARD_EXPERTS ALL_ON_CARD CARD_TIER CHUNKED SLICED PICTURES SEATED · SLICE_LINE
;;                   CHAIN_CARD — the card a seat's chain goes on on
;;   a layer each    arrays indexed by the layer's place in RUN: LAYER (its number), ENGRAM (true where it has the n-gram
;;                   memory), AT MO MV (its attention site's table, its MoE site's, its MoE site's for a picture's rows), EN
;;                   (its n-gram memory's table), EROWS (a chunk's n-gram rows), EK EXK EXS (the card's experts tables: its
;;                   own experts', its tier's, its tier's over a slice), S_EROWS (a slice's n-gram rows)
;;   a socket each   SOCKETS of them, socket `s` worker `s + FIRST_SOCKET`: SOCKET (its worker), ASKED (its answer to the
;;                   last share the card asked of it), ROUTED_INTO RROWS_INTO (where its share lands on the card);
;;                   ▶ deepseek4_cpu.lisp for what each runs
;;   the buffers     streams mixa mixb mix_in u hu e hm hn hnr routed routed_k handed_input picks logits_h res signs ones512 signs_row
;;                   fnw zero_h · a chunk's srows amix bmix handed_inputs xrows rrows awork TOKS ROWS_N · a slice's S_SROWS S_AMIX
;;                   S_BMIX S_HANDED_INPUTS S_XROWS S_RROWS · HERE (the position, how a chain ends, the layer the sockets compute)
;;   a seat's view binds its own streams, mixes, handed input, picks, routed sums, HERE, tables and arrays (▶ deepseek4.py SEAT_FIXED)


;; ── the token: its row of the embedding, un-rotated (Rᵀu = S ⊙ H·u), into every stream ──────────────────────────────
;; With EMBED_ON_CPU the table is the first socket's, which decodes the row (▶ deepseek4_cpu.lisp `xe`) for the card to copy
;; across, from the buffer the answer comes to, and un-rotate.
(if EMBED_ON_CPU
    (defun (embed_e tok)
      (begin (sys__node_array__set EMB_TOK 0 tok)
             (let ((emb_row (sys__scheduler__add (nth SOCKET 0) names xe))) (nn__buffer__copy (sys__answer__wait emb_row) u HIDDEN_BYTES))
             (nn__hadamard__rotate u ones512 hu HIDDEN)
             (nn__vector__pointwise_multiply hu signs_row e)))
    (defun (embed_e tok)
      (begin (nn__vector__convert (nn__vector__matrix_row EMBEDDING tok) u)
             (nn__hadamard__rotate u ones512 hu HIDDEN)
             (nn__vector__pointwise_multiply hu signs_row e))))

;; the embedding, halves, into each of the MULT streams, floats
(defun (embed tok)
  (let ((j 0))
    (embed_e tok)
    (while '(< j MULT)
           '(begin (nn__vector__convert_fp16_fp32 e (nn__vector__view streams (* j HIDDEN) HIDDEN nn__vector__datatype__fp32))
                   (set! j (+ j 1))))
    (type e)))


;; ── the head: the streams collapsed by the last site's mix (the model's `hc_pre` before its norm), the norm, the logits ──
(defun (logits)
  (begin (nn__vector__attention_hyper_connection_collapse_fp32 streams mixb hm HIDDEN MULT)
         (nn__vector__rmsnorm_fp32_fp16_fp16 hm fnw EPSILON hn)
         (nn__hadamard__rotate hn signs hnr HIDDEN)
         (nn__turboquant__gemv HEAD_CODES HEAD_SCALES hnr logits_h VOCAB HIDDEN HEAD_BITS)))

(defun (head)                                          ; the greedy token
  (begin (logits) (nn__result__argmax logits_h res) (nn__result__read res)))

(defun (head_logits)                                   ; the logits left for a sampler on the host
  (begin (logits) (type hm)))


;; ── the sockets: each handed layer `i`'s share of its picks, and their shares summed back ─────────────────────────────
;; HERE's third cell names the layer for the closure form each runs (▶ deepseek4_cpu.lisp). Each socket's answer is kept in
;; its cell of ASKED: the card waits on it there and copies the buffer it comes to — the socket's share — into
;; ROUTED_INTO's, the first socket's into `routed` and the others' added onto it.
(defun (sockets_start i closure_form)
  (let ((s 0))
    (sys__node_array__set HERE 2 i)
    (while '(< s SOCKETS)
           '(begin (sys__node_array__set ASKED s (sys__scheduler__add (nth SOCKET s) names closure_form)) (set! s (+ s 1))))
    (type handed_input)))

(defun (sockets_wait)
  (let ((s 0))
    (while '(< s SOCKETS) '(begin (sys__answer__wait (nth ASKED s)) (set! s (+ s 1))))))

;; the shares of `halves` halves each, `nbytes` bytes, into `into` (ROUTED_INTO or RROWS_INTO)
(defun (sockets_sum into nbytes halves)
  (let ((s 0))
    (while '(< s SOCKETS)
           '(begin (nn__buffer__copy (sys__answer__wait (nth ASKED s)) (nth into s) nbytes)
                   (if (< 0 s)
                       (nn__vector__add (nn__vector__view (nth into 0) 0 halves nn__vector__datatype__fp16)
                                        (nn__vector__view (nth into s) 0 halves nn__vector__datatype__fp16)
                                        (nn__vector__view (nth into 0) 0 halves nn__vector__datatype__fp16))
                       0)
                   (set! s (+ s 1))))
    (type handed_input)))


;; ── a layer at a position ───────────────────────────────────────────────────────────────────────────────────────────
;; The n-gram memory, the attention site, the router; a tier's card first — its visit marks the picks the card computes
;; before the sockets read them, and the card's share is queued; the sockets started, the card's own experts and the
;; shared expert run while they compute; their shares waited on, the writes a promotion held back let go, the shares
;; summed, the card's added, and the streams closed. With ALL_ON_CARD every expert is the card's: no socket is started.
(if ALL_ON_CARD
    (defun (lay i pos)
      (begin (if (nth ENGRAM i) (ai_deepseek_4__engram streams (nth EN i)) 0)
             (ai_deepseek_4__attention streams (nth AT i) pos)
             (ai_deepseek_4__route streams (nth MO i) handed_input picks)
             (ai_deepseek_4__experts handed_input picks (nth EK i) routed_k)
             (ai_deepseek_4__shared handed_input (nth MO i))
             (ai_deepseek_4__close streams (nth MO i) routed_k)
             (type streams)))
    (defun (lay i pos)
      (begin (if (nth ENGRAM i) (ai_deepseek_4__engram streams (nth EN i)) 0)
             (ai_deepseek_4__attention streams (nth AT i) pos)
             (ai_deepseek_4__route streams (nth MO i) handed_input picks)
             (if CARD_TIER (ai_deepseek_4__experts handed_input picks (nth EXK i) routed_k nn__expert_tier) 0)
             (sockets_start i xf)
             (if CARD_EXPERTS (ai_deepseek_4__experts handed_input picks (nth EK i) routed_k) 0)
             (ai_deepseek_4__shared handed_input (nth MO i))
             (sockets_wait)
             (if CARD_TIER (nn__expert_tier__written nn__expert_tier) 0)
             (sockets_sum ROUTED_INTO HIDDEN_BYTES HIDDEN)
             (if (or CARD_EXPERTS CARD_TIER) (nn__vector__add routed routed_k routed) 0)
             (ai_deepseek_4__close streams (nth MO i) routed)
             (type streams))))

(defun (layers pos)
  (let ((i 0))
    (while '(< i RUN) '(begin (lay i pos) (set! i (+ i 1))))
    (sys__release_defer__release_queue)                ; a token's deferred holds (▶ sys's `sys__release_defer`)
    (type streams)))

;; a token's position: its row of the embedding into the streams, then the layers
(defun (position tok pos)
  (let ((i 0))
    (embed tok)
    (while '(< i RUN) '(begin (lay i pos) (set! i (+ i 1))))
    (sys__release_defer__release_queue)                ; a token's deferred holds
    (type streams)))


;; ── two seats: a seat's position as a chain of steps (NN-155 ④, as the Qwen MoE's) ─────────────────────────────────
;; `lay` cut where it waits: a step runs a layer's n-gram memory, its attention and its router, hands the sockets the
;; layer's experts, runs the shared expert and ends continued on the sockets' answers (▶ sys's `sys__scheduler__continue`);
;; the next step — `chain_close`, once those answers are filled, each answer's name bound to the buffer it came to — copies
;; the routed sum across from them, closes the layer and asks the next layer's experts. So the card's worker is free while
;; the sockets compute, and another seat's step runs meanwhile. The same verbs over the same buffers in the same order as
;; `lay`. What a chain's steps carry is in its seat's HERE: the position, how it ends (▶ `chain_ends`), the layer. ⛔ A
;; PARAMETER IS A NAME LIKE ANY OTHER, bound while its procedure runs: hence `ending`, not `e`.
(if SEATED
    (begin
      (defun (chain_ends ending)
        (if (eq? ending 1) (head) (begin (if (eq? ending 2) (head_logits) (type streams)) 0)))
      ;; a step's answers are named in a quoted list `sys__scheduler__continue` binds: a socket a name
      (if (eq? SOCKETS 2)
          (defun (chain_ask i)
            (begin (sys__node_array__set HERE 2 i)
                   (if (nth ENGRAM i) (ai_deepseek_4__engram streams (nth EN i)) 0)
                   (ai_deepseek_4__attention streams (nth AT i) (nth HERE 0))
                   (ai_deepseek_4__route streams (nth MO i) handed_input picks)
                   (if CARD_TIER (ai_deepseek_4__experts handed_input picks (nth EXK i) routed_k nn__expert_tier) 0)
                   (let ((expert_sum0 (sys__scheduler__add (nth SOCKET 0) names xf))
                         (expert_sum1 (sys__scheduler__add (nth SOCKET 1) names xf)))
                     (begin (ai_deepseek_4__shared handed_input (nth MO i))
                            (sys__scheduler__continue CHAIN_CARD 0 chain_close '(expert_sum0 expert_sum1))))))
          (defun (chain_ask i)
            (begin (sys__node_array__set HERE 2 i)
                   (if (nth ENGRAM i) (ai_deepseek_4__engram streams (nth EN i)) 0)
                   (ai_deepseek_4__attention streams (nth AT i) (nth HERE 0))
                   (ai_deepseek_4__route streams (nth MO i) handed_input picks)
                   (if CARD_TIER (ai_deepseek_4__experts handed_input picks (nth EXK i) routed_k nn__expert_tier) 0)
                   (let ((expert_sum0 (sys__scheduler__add (nth SOCKET 0) names xf)))
                     (begin (ai_deepseek_4__shared handed_input (nth MO i))
                            (sys__scheduler__continue CHAIN_CARD 0 chain_close '(expert_sum0)))))))
      ;; the position's first step: its token in, the first layer's experts asked
      (defun (chain_position tok pos ending)
        (begin (sys__node_array__set HERE 0 pos) (sys__node_array__set HERE 1 ending) (embed tok) (chain_ask 0))))
    (< 0 1))

;; the step after a layer's sockets answered — inline, as every step of a seat's (▶ deepseek4.py `_run`): it keeps the
;; card's scratch between its verbs (NN-159) — then the next layer's experts asked, or the chain's end
(closure_form chain_close
  (sys__scheduler__compute_inline
    '(begin (if CARD_TIER (nn__expert_tier__written nn__expert_tier) 0)
            (if (eq? SOCKETS 2)
                (begin (nn__buffer__copy expert_sum0 routed HIDDEN_BYTES)
                       (nn__buffer__copy expert_sum1 routed1 HIDDEN_BYTES)
                       (nn__vector__add (nn__vector__view routed 0 HIDDEN nn__vector__datatype__fp16)
                                        (nn__vector__view routed1 0 HIDDEN nn__vector__datatype__fp16)
                                        (nn__vector__view routed 0 HIDDEN nn__vector__datatype__fp16)))
                (nn__buffer__copy expert_sum0 routed HIDDEN_BYTES))
            (if CARD_TIER (nn__vector__add routed routed_k routed) 0)
            (ai_deepseek_4__close streams (nth MO (nth HERE 2)) routed)
            (if (< (+ (nth HERE 2) 1) RUN) (chain_ask (+ (nth HERE 2) 1)) (chain_ends (nth HERE 1))))))


;; ── a prompt's chunk as rows ────────────────────────────────────────────────────────────────────────────────────────
;; `(rows_chunk first n)` embeds the chunk's tokens (TOKS) into the rows' streams, every row's first mix the one-hot
;; `mix_in`, runs every layer over them — the n-gram memory a row at a time where the layer has it; the attention site over
;; the rows (its matrices once a chunk, each row's attention in position order, its mix in its record of `amix`); the
;; router over every row (the picks in the rows' hands, the rotated inputs in `xrows`); the routed experts on the sockets
;; once over the chunk; the shared expert and the close over the rows — and leaves the last row's streams and mix where
;; the head reads them. ⛳ A CHUNK'S EXPERTS CAN TAKE LONGER THAN `sys__answer__wait` WAITS where the computation cannot
;; park, so the card asks `sys__answer__ready` of each answer until it is filled, then collects (as GLM's chunks do).
;; `sites` is MO, or MV for a picture's rows — which read no n-gram memory and the router's bias for pictures.
(defun (rows_layer i first n sites engram)
  (let ((t 0) (s 0))
    (if engram
        (while '(< t n)
               '(begin (nn__vector__copy (nn__vector__view (nth EROWS i) (* t ENGRAM_WIDTH) ENGRAM_WIDTH nn__vector__datatype__fp16) (nth ENG i))
                       (ai_deepseek_4__engram (nn__vector__view srows (* t STREAM_HALVES) STREAM_HALVES) (nth EN i))
                       (set! t (+ t 1))))
        0)
    (ai_deepseek_4__attention_rows srows (nth AT i) first n amix bmix awork)
    (ai_deepseek_4__route_rows srows (nth sites i) handed_inputs n amix bmix xrows awork)
    (sockets_start i xr)
    (while '(< s SOCKETS)
           '(begin (while '(sys__eq (sys__answer__ready (nth ASKED s)) (< 1 0)) '(< 0 1)) (set! s (+ s 1))))
    (sockets_sum RROWS_INTO (* n HIDDEN_BYTES) (* n HIDDEN))
    (ai_deepseek_4__close_rows srows (nth sites i) xrows rrows n bmix awork)
    n))

;; the chunk's `n` tokens embedded into the rows' streams, each row's first mix `mix_in`
(defun (rows_embed n)
  (let ((t 0) (j 0))
    (while '(< t n)
           '(begin (embed_e (nth TOKS t))
                   (set! j 0)
                   (while '(< j MULT)
                          '(begin (nn__vector__convert_fp16_fp32 e (nn__vector__view srows (+ (* t STREAM_FLOATS) (* j HIDDEN)) HIDDEN nn__vector__datatype__fp32))
                                  (set! j (+ j 1))))
                   (nn__buffer__copy mix_in (nn__vector__view bmix (* t MIX_HALVES) MIX_HALVES) (* 2 MIX_HALVES))
                   (set! t (+ t 1))))
    n))

;; the last row's streams and mix where the head reads them
(defun (rows_last n)
  (begin (nn__buffer__copy (nn__vector__view srows (* (- n 1) STREAM_HALVES) STREAM_HALVES) streams (* 2 STREAM_HALVES))
         (nn__buffer__copy (nn__vector__view bmix (* (- n 1) MIX_HALVES) MIX_HALVES) mixb (* 2 MIX_HALVES))
         (type streams)))

(defun (rows_chunk first n)
  (let ((i 0))
    (rows_embed n)
    (while '(< i RUN) '(begin (rows_layer i first n MO (nth ENGRAM i)) (set! i (+ i 1))))
    (sys__release_defer__release_queue)                ; a chunk's deferred holds
    (rows_last n)))

;; a picture's chunk: embedded as any chunk, its rows then written over the streams (▶ deepseek4.py `_rows`), then its layers
(if PICTURES
    (defun (rows_pictures first n)
      (let ((i 0))
        (while '(< i RUN) '(begin (rows_layer i first n MV (< 1 0)) (set! i (+ i 1))))
        (sys__release_defer__release_queue)            ; a chunk's deferred holds
        (rows_last n)))
    (< 0 1))


;; ── a slice read layer-major (▶ deepseek4.py `_prefill_streamed`) ─────────────────────────────────────────────────
;; Chunk `c` of `k` (`w` rows, the last `last_n`) its own rows of the slice's parts; the layer's routed experts over all
;; the slice's rows on the card — the note gives the tier every pick, none promoted (its line past any slice's picks), the
;; rest streamed through its ring.
(if SLICED
    (begin
      ;; chunk `c`'s `n` rows of a part of the slice, `halves` a row; and row `t` of chunk `c`
      (defun (slice_part v c w n halves)
        (nn__vector__view v (* (* c w) halves) (* n halves)))
      (defun (slice_embed all)
        (let ((t 0) (j 0))
          (while '(< t all)
                 '(begin (embed_e (nth TOKS t))
                         (set! j 0)
                         (while '(< j MULT)
                                '(begin (nn__vector__convert_fp16_fp32 e (nn__vector__view S_SROWS (+ (* t STREAM_FLOATS) (* j HIDDEN)) HIDDEN nn__vector__datatype__fp32))
                                        (set! j (+ j 1))))
                         (nn__buffer__copy mix_in (nn__vector__view S_BMIX (* t MIX_HALVES) MIX_HALVES) (* 2 MIX_HALVES))
                         (set! t (+ t 1))))
          all))
      (defun (slice_layer i first k last_n w)
        (let ((c 0) (n w) (t 0) (all (+ (* (- k 1) w) last_n)))
          (while '(< c k)
                 '(begin (set! n (if (eq? c (- k 1)) last_n w))
                         (if (nth ENGRAM i)
                             (begin (set! t 0)
                                    (while '(< t n)
                                           '(begin (nn__vector__copy (nn__vector__view (nth S_EROWS i) (* (+ (* c w) t) ENGRAM_WIDTH) ENGRAM_WIDTH nn__vector__datatype__fp16) (nth ENG i))
                                                   (ai_deepseek_4__engram (nn__vector__view S_SROWS (* (+ (* c w) t) STREAM_HALVES) STREAM_HALVES) (nth EN i))
                                                   (set! t (+ t 1)))))
                             0)
                         (ai_deepseek_4__attention_rows (slice_part S_SROWS c w n STREAM_HALVES) (nth AT i) (+ first (* c w)) n
                                                        (slice_part S_AMIX c w n MIX_HALVES) (slice_part S_BMIX c w n MIX_HALVES) awork)
                         (ai_deepseek_4__route_rows (slice_part S_SROWS c w n STREAM_HALVES) (nth MO i) (slice_part S_HANDED_INPUTS c w n (quotient HANDED_INPUT_ROW 2)) n
                                                    (slice_part S_AMIX c w n MIX_HALVES) (slice_part S_BMIX c w n MIX_HALVES)
                                                    (slice_part S_XROWS c w n HIDDEN) awork)
                         (set! c (+ c 1))))
          (nn__expert_tier__note S_HANDED_INPUTS nn__expert_tier (nth LAYER i) all HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT SLICE_LINE)
          (ai_deepseek_4__experts_rows S_HANDED_INPUTS (nth EXS i) S_RROWS all nn__expert_tier)
          (set! c 0)
          (while '(< c k)
                 '(begin (set! n (if (eq? c (- k 1)) last_n w))
                         (ai_deepseek_4__close_rows (slice_part S_SROWS c w n STREAM_HALVES) (nth MO i) (slice_part S_XROWS c w n HIDDEN)
                                                    (slice_part S_RROWS c w n HIDDEN) n (slice_part S_BMIX c w n MIX_HALVES) awork)
                         (set! c (+ c 1))))
          all))
      (defun (rows_slice first k last_n w)
        (let ((i 0) (all (+ (* (- k 1) w) last_n)))
          (slice_embed all)
          (while '(< i RUN) '(begin (slice_layer i first k last_n w) (set! i (+ i 1))))
          (nn__buffer__copy (nn__vector__view S_SROWS (* (- all 1) STREAM_HALVES) STREAM_HALVES) streams (* 2 STREAM_HALVES))
          (nn__buffer__copy (nn__vector__view S_BMIX (* (- all 1) MIX_HALVES) MIX_HALVES) mixb (* 2 MIX_HALVES))
          (type streams))))
    (< 0 1))
