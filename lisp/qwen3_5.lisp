;; QWEN 3.5 — the DeltaNet-and-attention family: dense (the 27B) or with routed experts (the 35B-A3B, the 122B, the 397B).
;;
;; A token is `(begin (position tok pos) (head))`: the token's embedding, the rotary angles, every layer this machine runs,
;; and the head — and an answer is `(generate tok pos n …)` (▶ generate.lisp), that a token at a time until an end
;; token, on the card. A layer is a mixer — a DeltaNet layer's or an attention layer's, its residual included — then
;; the MLP: dense, or the routed experts. A prompt runs as rows, each layer once over a chunk of them:
;; `(begin (embed_rows n) (rows first n))`.
;;
;; What the boot binds before this file is read (▶ qwen3_5.py `_bindings`):
;;   the shape       HIDDEN HIDDEN_BYTES VOCAB EPSILON THETA ROTARY RUN — RUN the layers this machine runs
;;                   EMBEDDING — the embedding table, a TurboQuant matrix (VOCAB rows of HIDDEN) in RAM
;;                   PROMPT — a prompt chunk's tokens (OUT STOP STOPS SEEN, `generate`'s: ▶ generate.lisp)
;;                   HEAD_CODES HEAD_SCALES HEAD_BITS — the head's two planes
;;   the settings    ROTATED (the pack keeps its residual rotated) · TIERED (the attention cache in tiers) · ROUTED (the
;;                   model has routed experts) · FUSED (the MoE as one word) · EXPERTS_ON_CPU · CARD_TIER · MIXED (dense
;;                   layers before the routed ones, MiniCPM5's first) — true or false;
;;                   AHEAD — how many of the next layer's experts the CPU reads ahead from the disk, 0 as many as it starts
;;                   while a layer computes
;;   a layer each    arrays indexed by the layer's place in RUN: DELTANET (true for a DeltaNet layer), DENSE (with MIXED:
;;                   true for a dense layer, whose MLP and MLP_ROWS hold its tables), LAYER (its number),
;;                   MIXER and MIXER_ROWS (its mixer's table, a position's and a chunk's), and the MLP's tables — MLP and
;;                   MLP_ROWS (dense), MOE (the fused MoE's), PRE POST EXPERTS (the MoE in three), EXPERTS_TIER and
;;                   EXPERTS_TIER_ROWS (the card's tier), AHEAD_NEXT (the next layer's place in RUN where its experts are
;;                   read ahead, 0 where they are not). A table is a node array of planes and integers; the cells each
;;                   verb reads are named in its package's contracts/objects/ — ai_qwen_3's, and nn's for the dense MLP.
;;   the states      STATE_TABLE — the collection of the DeltaNet layers' states; STATE_UP_AT STATE_UP_BYTES and
;;                   STATE_DOWN_AT STATE_DOWN_BYTES — a layer's slot's two halves, its state and its convolution's window;
;;                   STATE_SLOT — the slot of the seat whose view runs (each seat's view binds its own)
;;   the buffers     x h h1 handed_input picks guess routed xs h1s handed_inputs rrows logits_h res … (▶ qwen3_5.py `_buffers`)


;; ── the token: its row of the embedding, decoded where it is wanted ─────────────────────────────────────────────────
;; EMBEDDING is a matrix in RAM the card reads a row of in place, `(nn__vector__matrix_row EMBEDDING tok)` — its codes and its
;; scale — a TurboQuant vector decoded with `nn__vector__convert`: the embedding stays in RAM and only a row crosses. With EMBED_ON_CPU the table
;; is the CPU worker's (c_embedding) and the CPU decodes the row (▶ qwen3_5_cpu.lisp `xe`), the card copying it across:
;; where the card's family keeps mapped RAM as a copy of its own, the table neither crosses nor takes the card's room.
(if EMBED_ON_CPU
    (if ROTATED
        (defun (embed_into tok into)
          (begin (sys__node_array__set EMB_TOK 0 tok)
                 (let ((emb_row (sys__scheduler__add CPU names xe)))       ; answered as the CPU's c_emb
                   (nn__buffer__copy (sys__answer__wait emb_row) into HIDDEN_BYTES))
                 (type x)))
        (defun (embed_into tok into)
          (let ((u (nn__vector__getnew HIDDEN nn__vector__datatype__tqfp16)) (hu (nn__vector__getnew HIDDEN nn__vector__datatype__fp16)))
            (sys__node_array__set EMB_TOK 0 tok)
            (let ((emb_row (sys__scheduler__add CPU names xe)))
              (nn__buffer__copy (sys__answer__wait emb_row) u HIDDEN_BYTES))
            (nn__hadamard__rotate u ones512 hu HIDDEN)
            (nn__vector__pointwise_multiply hu signs_row into)
            (type x))))
    (if ROTATED
        (defun (embed_into tok into)                   ; rotated: the row decoded is R·e, the residual's own basis — decoded
          (let ((u (nn__vector__getnew HIDDEN nn__vector__datatype__tqfp16)))   ; into tqfp16, which only decodes (into
            (nn__vector__convert (nn__vector__matrix_row EMBEDDING tok) u)    ; fp16 the conversion turns it back), and
            (nn__buffer__copy u into HIDDEN_BYTES)                            ; its halves copied as they are
            (type x)))
        (defun (embed_into tok into)                   ; un-rotated: Rᵀu = S ⊙ H·u, u the row decoded and still turned (tqfp16)
          (let ((u (nn__vector__getnew HIDDEN nn__vector__datatype__tqfp16)) (hu (nn__vector__getnew HIDDEN nn__vector__datatype__fp16)))
            (nn__vector__convert (nn__vector__matrix_row EMBEDDING tok) u)
            (nn__hadamard__rotate u ones512 hu HIDDEN)
            (nn__vector__pointwise_multiply hu signs_row into)
            (type x)))))

(defun (embed tok)
  (embed_into tok x))

;; a prompt's `n` tokens, PROMPT's first `n`, a row of xs each — with the table the CPU's and rotated, its `n` rows in one
;; hand-off (▶ qwen3_5_cpu.lisp `xer`) and one copy
(defun (embed_rows_each n)
  (let ((i 0) (at 0))
    (while '(< i n)
           '(begin (embed_into (nth PROMPT i) (nn__vector__view xs at HIDDEN))
                   (set! at (+ at HIDDEN)) (set! i (+ i 1))))
    (type xs)))
(if EMBED_ROWS_ON_CPU                                   ; EMBED_ON_CPU and ROTATED
    (defun (embed_rows n)
      (begin (sys__node_array__set EMB_TOK 1 n)
             (let ((emb_rows (sys__scheduler__add CPU names xer)))     ; answered as the CPU's c_embs
               (nn__buffer__copy (sys__answer__wait emb_rows) xs (* n HIDDEN_BYTES)))
             (type xs)))
    (defun (embed_rows n)
      (embed_rows_each n)))


;; ── the head: the final norm, then the logits ───────────────────────────────────────────────────────────────────────
(if ROTATED
    (defun (logits)
      (begin (nn__vector__rmsnorm x fnw EPSILON h)
             (nn__turboquant__gemv HEAD_CODES HEAD_SCALES h logits_h VOCAB HIDDEN HEAD_BITS)))
    (defun (logits)
      (begin (nn__vector__rmsnorm x fnw EPSILON h)
             (nn__hadamard__rotate h signs h1 HIDDEN)
             (nn__turboquant__gemv HEAD_CODES HEAD_SCALES h1 logits_h VOCAB HIDDEN HEAD_BITS))))

(defun (head)                                          ; the greedy token
  (begin (logits) (nn__result__argmax logits_h res) (nn__result__read res)))

(defun (head_logits)                                   ; the logits left for a sampler on the host
  (begin (logits) (type x)))


;; ── a layer's mixer, writing what the MLP reads into `into` ─────────────────────────────────────────────────────────
(if TIERED
    (defun (mixer i pos into)
      (if (nth DELTANET i)
          (ai_qwen_3__deltanet x (nth MIXER i) into)
          (ai_qwen_3__attention_tiered x (nth MIXER i) pos into)))
    (defun (mixer i pos into)
      (if (nth DELTANET i)
          (ai_qwen_3__deltanet x (nth MIXER i) into)
          (ai_qwen_3__attention x (nth MIXER i) pos into))))

(if TIERED
    (defun (mixer_rows i first n)
      (if (nth DELTANET i)
          (ai_qwen_3__deltanet_rows xs (nth MIXER_ROWS i) h1s n)
          (ai_qwen_3__attention_tiered_rows xs (nth MIXER_ROWS i) first h1s n)))
    (defun (mixer_rows i first n)
      (if (nth DELTANET i)
          (ai_qwen_3__deltanet_rows xs (nth MIXER_ROWS i) h1s n)
          (ai_qwen_3__attention_rows xs (nth MIXER_ROWS i) first h1s n))))


;; ── a layer at a position, and a layer over a prompt's rows: the mixer, then the MLP — one of five ──────────────────
;; ① dense · ② the MoE as one word · ③ the MoE in three on the card · ④ the routed experts on the CPU · ⑤ and a card's
;; tier of them beside the CPU's · ⑥ dense layers before routed ones, each layer ① or ④ as DENSE says. With the experts on the CPU the card routes into `handed_input`, the CPU worker runs the
;; closure form `xq` over the layer named in HERE (▶ qwen3_5_cpu.lisp), and the card closes the layer with the routed sum:
;; the answer `sys__scheduler__add` returns is the buffer the CPU computed into, so the card waits on that answer, not on
;; the CPU, and copies from the buffer it is left holding.
;; the router into `handed_input` — and, where the experts are read ahead from the disk (AHEAD_NEXT, NN-138), the next layer's
;; router on the same input, its likeliest picks into `guess` for the CPU to read the first of (▶ qwen3_5_cpu.lisp `xq`)
(defun (route i)
  (if (< 0 (nth AHEAD_NEXT i))
      (ai_qwen_3__pre_expert h1 (nth PRE i) handed_input picks (nth PRE (nth AHEAD_NEXT i)) guess)
      (ai_qwen_3__pre_expert h1 (nth PRE i) handed_input picks)))
(if MIXED
    (defun (layer i pos)                               ; ⑥
      (if (nth DENSE i)
          (begin (mixer i pos h1) (nn__vector__mlp h1 (nth MLP i) x) (type x))
          (if EXPERTS_ON_CPU
              (begin (mixer i pos h1)
                     (route i)
                     (sys__node_array__set HERE 0 i)
                     (let ((expert_sum (sys__scheduler__add CPU names xq)))
                       (nn__buffer__copy (sys__answer__wait expert_sum) routed HIDDEN_BYTES))
                     (ai_qwen_3__post_expert h1 handed_input routed (nth POST i) x)
                     (type x))
              (begin (mixer i pos h1)                  ; ③'s words: the experts on the card
                     (ai_qwen_3__pre_expert h1 (nth PRE i) handed_input picks)
                     (ai_qwen_3__experts handed_input picks (nth EXPERTS i) routed)
                     (ai_qwen_3__post_expert h1 handed_input routed (nth POST i) x)
                     (type x)))))
(if ROUTED
    (if EXPERTS_ON_CPU
        (if CARD_TIER
            (defun (layer i pos)                       ; ⑤
              (begin (mixer i pos h1)
                     (ai_qwen_3__pre_expert h1 (nth PRE i) handed_input picks)
                     ;; the tier's visit first, so the CPU starts on its picks beside the card's, not after them
                     (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER i) routed_k nn__expert_tier 1)
                     (sys__node_array__set HERE 0 i)
                     (let ((expert_sum (sys__scheduler__add CPU names xq_ready)))
                       (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER i) routed_k nn__expert_tier)
                       (nn__buffer__copy (sys__answer__wait expert_sum) routed HIDDEN_BYTES))
                     (nn__vector__add routed routed_k routed)
                     (ai_qwen_3__post_expert h1 handed_input routed (nth POST i) x)
                     (type x)))
            (defun (layer i pos)                       ; ④
              (begin (mixer i pos h1)
                     (route i)
                     (sys__node_array__set HERE 0 i)
                     (let ((expert_sum (sys__scheduler__add CPU names xq)))
                       (nn__buffer__copy (sys__answer__wait expert_sum) routed HIDDEN_BYTES))
                     (ai_qwen_3__post_expert h1 handed_input routed (nth POST i) x)
                     (type x))))
        (if FUSED
            (defun (layer i pos)                       ; ②
              (begin (mixer i pos h1) (ai_qwen_3__moe h1 (nth MOE i) x) (type x)))
            (defun (layer i pos)                       ; ③
              (begin (mixer i pos h1)
                     (ai_qwen_3__pre_expert h1 (nth PRE i) handed_input picks)
                     (ai_qwen_3__experts handed_input picks (nth EXPERTS i) routed)
                     (ai_qwen_3__post_expert h1 handed_input routed (nth POST i) x)
                     (type x)))))
    (defun (layer i pos)                               ; ①
      (begin (mixer i pos h) (nn__vector__mlp h (nth MLP i) x) (type x)))))

;; ⭐ THE EXPERTS A SOCKET EACH (SOCKETS 2, ▶ qwen3_5.py `experts_sockets`): ④ and ⑤ with both sockets' CPU workers handed
;;   the layer — each sums the picks in its share of the experts (▶ qwen3_5_cpu.lisp `socket_xq`) — and the two sums
;;   added; beside a card's tier its own picks computed while the CPUs compute theirs, and added after them.
;; ⛔ A TOP-LEVEL `if` ANSWERS TRUE ON EITHER ARM: the boot defines it as it defines a `defun` (▶ machine.py `defun`)
(defun (socket_experts i)
  (begin (sys__node_array__set HERE 0 i)
         (let ((first_sum (sys__scheduler__add CPU names socket_xq))
               (second_sum (sys__scheduler__add (+ CPU 1) names socket_xq)))
           (if CARD_TIER (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER i) routed_k nn__expert_tier) 0)
           (nn__buffer__copy (sys__answer__wait first_sum) routed HIDDEN_BYTES)
           (nn__buffer__copy (sys__answer__wait second_sum) routed_socket HIDDEN_BYTES))
         (nn__vector__add routed routed_socket routed)))
(if (eq? SOCKETS 2)
    (if CARD_TIER
        (defun (layer i pos)                           ; ⑤, a socket each
          (begin (mixer i pos h1)
                 (ai_qwen_3__pre_expert h1 (nth PRE i) handed_input picks)
                 (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER i) routed_k nn__expert_tier 1)
                 (socket_experts i)
                 (nn__vector__add routed routed_k routed)
                 (ai_qwen_3__post_expert h1 handed_input routed (nth POST i) x)
                 (type x)))
        (defun (layer i pos)                           ; ④, a socket each
          (begin (mixer i pos h1)
                 (route i)
                 (socket_experts i)
                 (ai_qwen_3__post_expert h1 handed_input routed (nth POST i) x)
                 (type x))))
    (< 0 1))

;; a prompt's: with the experts on the CPU, the card routes every row into its handed input row, the CPU runs each expert once
;; over the rows that picked it, the card closes every row — waited for without a bound, as a chunk's experts read from
;; the disk can outlast `sys__answer__wait`'s wait. A card's tier takes its share of the chunk first and computes it while
;; the CPU computes the rest.
(if MIXED
    (defun (rows_layer i first n)                      ; ⑥
      (if (nth DENSE i)
          (begin (mixer_rows i first n) (nn__matrix__mlp h1s (nth MLP_ROWS i) xs n) (type xs))
          (if EXPERTS_ON_CPU
              (begin (mixer_rows i first n)
                     (ai_qwen_3__pre_expert_rows h1s (nth PRE i) handed_inputs n)
                     (sys__node_array__set HERE 0 i) (sys__node_array__set nrows 0 n)
                     (let ((expert_sums (sys__scheduler__add CPU names xr)))
                       (while '(eq? (sys__answer__ready expert_sums) (< 1 0)) '(< 0 1))
                       (nn__buffer__copy (sys__answer__wait expert_sums) rrows ROWS_BYTES))
                     (ai_qwen_3__post_expert_rows h1s handed_inputs rrows (nth POST i) xs n)
                     (type xs))
              (begin (mixer_rows i first n)            ; the MoE in three on the card
                     (ai_qwen_3__pre_expert_rows h1s (nth PRE i) handed_inputs n)
                     (ai_qwen_3__experts_rows handed_inputs (nth EXPERTS_ROWS i) rrows n)
                     (ai_qwen_3__post_expert_rows h1s handed_inputs rrows (nth POST i) xs n)
                     (type xs)))))
(if ROUTED
    (if EXPERTS_ON_CPU
        (if CARD_TIER
            (defun (rows_layer i first n)              ; ⑤
              (begin (mixer_rows i first n)
                     (ai_qwen_3__pre_expert_rows h1s (nth PRE i) handed_inputs n)
                     (nn__expert_tier__note handed_inputs nn__expert_tier (nth LAYER i) n HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT
                                            nn__expert_major__vram_promotion_threshold_picks)
                     (sys__node_array__set HERE 0 i) (sys__node_array__set nrows 0 n)
                     (let ((expert_sums (sys__scheduler__add CPU names xr)))
                       (ai_qwen_3__experts_rows handed_inputs (nth EXPERTS_TIER_ROWS i) rrows_k n nn__expert_tier)
                       (while '(eq? (sys__answer__ready expert_sums) (< 1 0)) '(< 0 1))
                       (nn__buffer__copy (sys__answer__wait expert_sums) rrows ROWS_BYTES))
                     (nn__vector__add rrows rrows_k rrows)
                     (ai_qwen_3__post_expert_rows h1s handed_inputs rrows (nth POST i) xs n)
                     (type xs)))
            (defun (rows_layer i first n)              ; ④
              (begin (mixer_rows i first n)
                     (ai_qwen_3__pre_expert_rows h1s (nth PRE i) handed_inputs n)
                     (sys__node_array__set HERE 0 i) (sys__node_array__set nrows 0 n)
                     (let ((expert_sums (sys__scheduler__add CPU names xr)))
                       (while '(eq? (sys__answer__ready expert_sums) (< 1 0)) '(< 0 1))
                       (nn__buffer__copy (sys__answer__wait expert_sums) rrows ROWS_BYTES))
                     (ai_qwen_3__post_expert_rows h1s handed_inputs rrows (nth POST i) xs n)
                     (type xs))))
        (defun (rows_layer i first n)                  ; ② ③ — a chunk's MoE is one word either way
          (begin (mixer_rows i first n) (ai_qwen_3__moe_rows h1s (nth MOE i) xs n) (type xs))))
    (defun (rows_layer i first n)                      ; ①
      (begin (mixer_rows i first n) (nn__matrix__mlp h1s (nth MLP_ROWS i) xs n) (type xs)))))


;; ── every layer this machine runs ───────────────────────────────────────────────────────────────────────────────────
(defun (layers pos)
  (let ((i 0))
    (while '(< i RUN) '(begin (layer i pos) (set! i (+ i 1))))
    (type x)))

(defun (rows first n)
  (let ((i 0))
    (while '(< i RUN) '(begin (rows_layer i first n) (set! i (+ i 1))))
    (type xs)))


;; ── a prompt read layer-major: a slice of chunks, every layer once over all of it (NN-115 ③) ─────────────────────────
;; With STREAM (▶ qwen3_5.py `_prefill_streamed`) a slice of chunks is held on the card — XS_S its residual rows, H1S_S
;; its mixed rows, HANDED_INPUTS_S its handed inputs, RROWS_S its routed rows — and each layer runs once over it: every chunk's mixer and
;; router in order, then the layer's experts once over all the slice's rows, streamed onto the card through the tier's
;; ring (a note with NOTE_STREAM: every pick the card's, the ones picked the line's times or more into the tier first, so
;; the tier is as warm after the prompt as read a chunk at a time), then every chunk's close. An expert crosses the link once a slice,
;; where read a chunk at a time it would cross once a chunk. `w` rows a chunk, the slice's last chunk `last_n` of them.
(if STREAM
    (begin
      ;; a chunk's `n` tokens, PROMPT's first `n`, into the slice from its row `row`
      (defun (embed_slice row n w)
        (let ((i 0) (at (* row HIDDEN)))
          (while '(< i n)
                 '(begin (embed_into (nth PROMPT i) (nn__vector__view XS_S at HIDDEN))
                         (set! at (+ at HIDDEN)) (set! i (+ i 1))))
          (type XS_S)))
      ;; chunk `c`'s `n` rows of a part of the slice, `halves` a row
      (defun (part_rows v c n halves w)
        (nn__vector__view v (* c (* w halves)) (* n halves)))
      (if TIERED
          (defun (slice_mixer i first xs_v h1s_v n)
            (if (nth DELTANET i)
                (ai_qwen_3__deltanet_rows xs_v (nth MIXER_ROWS i) h1s_v n)
                (ai_qwen_3__attention_tiered_rows xs_v (nth MIXER_ROWS i) first h1s_v n)))
          (defun (slice_mixer i first xs_v h1s_v n)
            (if (nth DELTANET i)
                (ai_qwen_3__deltanet_rows xs_v (nth MIXER_ROWS i) h1s_v n)
                (ai_qwen_3__attention_rows xs_v (nth MIXER_ROWS i) first h1s_v n))))
      (defun (slice_layer i first k last_n w)
        (let ((c 0) (n w) (all (+ (* (- k 1) w) last_n)))
          (while '(< c k)
                 '(begin (set! n (if (eq? c (- k 1)) last_n w))
                         (slice_mixer i (+ first (* c w)) (part_rows XS_S c n HIDDEN w) (part_rows H1S_S c n HIDDEN w) n)
                         (ai_qwen_3__pre_expert_rows (part_rows H1S_S c n HIDDEN w) (nth PRE i)
                                                     (part_rows HANDED_INPUTS_S c n HANDED_INPUT_HALVES w) n)
                         (set! c (+ c 1))))
          (nn__expert_tier__note HANDED_INPUTS_S nn__expert_tier (nth LAYER i) all HANDED_INPUT_ROW HANDED_INPUT_PICKS_AT
                                 (+ nn__expert_major__vram_promotion_threshold_picks NOTE_STREAM))
          (ai_qwen_3__experts_rows HANDED_INPUTS_S (nth EXPERTS_SLICE_ROWS i) RROWS_S all nn__expert_tier)
          (set! c 0)
          (while '(< c k)
                 '(begin (set! n (if (eq? c (- k 1)) last_n w))
                         (ai_qwen_3__post_expert_rows (part_rows H1S_S c n HIDDEN w) (part_rows HANDED_INPUTS_S c n HANDED_INPUT_HALVES w)
                                                      (part_rows RROWS_S c n HIDDEN w) (nth POST i)
                                                      (part_rows XS_S c n HIDDEN w) n)
                         (set! c (+ c 1))))
          (type XS_S)))
      (defun (rows_slice first k last_n w)
        (let ((i 0))
          (while '(< i RUN) '(begin (slice_layer i first k last_n w) (set! i (+ i 1))))
          (type XS_S))))
    (defun (rows_slice first k last_n w)               ; no slice: the prompt is read a chunk at a time
      (type xs)))

;; a token's position: its embedding, the angles, the layers
(defun (position tok pos)
  (begin (embed tok) (nn__vector__rope_angles cs pos THETA ROTARY) (layers pos)))


;; ── a conversation from nothing ─────────────────────────────────────────────────────────────────────────────────────
;; `(reset)`: every DeltaNet layer's state and its convolution's window to zero — the slot of the seat whose view runs
;; it, on the worker that runs it, so each card of a group zeroes its own. An attention layer's cache needs nothing: a
;; position reads only the rows it has written.
(defun (state_half i half_at half_bytes)                ; layer `i`'s state, one half of its slot, as the bytes it holds
  (nn__vector__view (nn__element_cache__view (nth LAYER i) STATE_TABLE STATE_SLOT half_at half_bytes)
                    0 half_bytes nn__vector__datatype__byte))
(defun (reset)
  (let ((i 0))
    (while '(< i RUN)
           '(begin (if (nth DELTANET i)
                       (begin (nn__vector__zero (state_half i STATE_UP_AT STATE_UP_BYTES))
                              (nn__vector__zero (state_half i STATE_DOWN_AT STATE_DOWN_BYTES)))
                       0)
                   (set! i (+ i 1))))
    (type x)))


;; ── a seat's position as a chain of steps, a layer's experts between two (CHAIN: the model holds seats) ──────────────
;; ④'s layer cut where it waits: a step runs a layer's mixer and router, hands the CPU the layer's experts, and ends
;; continued on the CPU's answer (▶ sys's `sys__scheduler__continue`); the next step, once that answer is filled, closes
;; the layer and asks the next one's experts. So the card's block is free while the CPU computes, and another seat's
;; step runs meanwhile. Each seat runs in a view of its own (▶ qwen3_5.py `load`): the program's names bound to that
;; seat's buffers, its state its slot of every layer's, `names` the view the CPU computes its experts in. HERE is what
;; its steps carry between them: 0 the layer, 1 the position, 2 how the position ends (▶ `ends`). The rotary position
;; comes from the host — `rpos`, the position less the seat's lag after a picture — so no seat reads another's LAG.
;; ⛔ A PARAMETER IS A NAME LIKE ANY OTHER, bound while its procedure runs: hence `ending`, not `e`
(if CHAIN
    (begin
      (defun (ends ending) (if (eq? ending 1) (head) (begin (if (eq? ending 2) (head_logits) (type x)) 0)))
      (defun (chain_ask i)
        (begin (mixer i (nth HERE 1) h1)
               (route i)
               (sys__node_array__set HERE 0 i)
               (let ((expert_sum (sys__scheduler__add CPU names xq)))
                 (sys__scheduler__continue CARD 0 c_close '(expert_sum)))))
      ;; continued once the answer is filled, `expert_sum` bound to what it came to: the CPU's buffer
      (defun (chain_close)
        (let ((i (nth HERE 0)))
          (nn__buffer__copy expert_sum routed HIDDEN_BYTES)
          (ai_qwen_3__post_expert h1 handed_input routed (nth POST i) x)
          (if (< (+ i 1) RUN) (chain_ask (+ i 1)) (ends (nth HERE 2)))))
      ;; with a card's tier (CARD_TIER — a conversation a card keeps one, NN-166): the tier's visit before the CPU is asked,
      ;; the card's own picks beside it, its share added at the close (▶ ⑤, and qwen4_exp.lisp's tiered chain)
      (if CARD_TIER
          (begin
            (defun (chain_ask i)
              (begin (mixer i (nth HERE 1) h1)
                     (route i)
                     (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER i) routed_k nn__expert_tier 1)
                     (sys__node_array__set HERE 0 i)
                     (let ((expert_sum (sys__scheduler__add CPU names xq_ready)))
                       (ai_qwen_3__experts handed_input picks (nth EXPERTS_TIER i) routed_k nn__expert_tier)
                       (sys__scheduler__continue CARD 0 c_close '(expert_sum)))))
            (defun (chain_close)
              (let ((i (nth HERE 0)))
                (nn__buffer__copy expert_sum routed HIDDEN_BYTES)
                (nn__vector__add routed routed_k routed)
                (ai_qwen_3__post_expert h1 handed_input routed (nth POST i) x)
                (if (< (+ i 1) RUN) (chain_ask (+ i 1)) (ends (nth HERE 2))))))
          (< 0 1))
      ;; the position's first step: its token in, its angles at its rotary position, the first layer's experts asked
      (defun (chain_position tok pos rpos ending)
        (begin (sys__node_array__set HERE 1 pos)
               (sys__node_array__set HERE 2 ending)
               (embed tok)
               (nn__vector__rope_angles cs rpos THETA ROTARY)
               (chain_ask 0))))
    (< 0 1))

;; what a seat's step continues as: the layer's close and the next one's ask — a top-level form, the machine's (▶
;; machine.py `load_source`), frozen whether or not the model holds seats and run only where it does; inline, as every
;; step of a seat's (▶ qwen3_5.py `_run`): it keeps the card's scratch between its verbs (NN-159)
(closure_form c_close (sys__scheduler__compute_inline '(chain_close)))
