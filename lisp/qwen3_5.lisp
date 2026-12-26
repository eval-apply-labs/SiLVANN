;; QWEN 3.5 — the DeltaNet-and-attention family: dense (the 27B) or with routed experts (the 35B-A3B, the 122B, the 397B).
;;
;; A token is `(begin (position tok pos) (head))` — llm_base's `position` over this file's `decode` (▶ lisp/llm_base.lisp):
;; the token's embedding, the rotary angles, every layer this machine runs,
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
;;                   while a layer computes; COMPOSED — a position's mixers written below over nn's verbs rather than
;;                   ai_qwen_3's (▶ the sites); PRODUCTS — those mixers as lists of products, SITE a layer's lists and
;;                   views (▶ `bind_products`)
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


;; ── the sites: what a position's DeltaNet layer and attention layer are ─────────────────────────────────────────────
;; NN-313: each site's name bound when the file loads, so a contract chosen for the products is a rebinding of the name.
;; With COMPOSED a site is a composition below over nn's verbs — today's doors, the products the exact ones — and the
;; mixer calls it by the site's name; without it the mixer calls ai_qwen_3's verbs as it always has. A prompt's rows are
;; ai_qwen_3's either way: their GEMMs over pairs, the conv over rows, the step over rows and the causal attention have no
;; verb of nn's a program can call.
(if COMPOSED
    (begin
      (defun (deltanet_layer residual table into)
        (deltanet_exact residual table into))
      (if TIERED
          (defun (full_attention_layer residual table position into)
            (full_attention_tiered_exact residual table position into))
          (defun (full_attention_layer residual table position into)
            (full_attention_exact residual table position into))))
    (< 0 1))


;; ── the compositions over nn's verbs: each ai_qwen_3 verb's doors in its order, over its table and its scratch ──────
;; Where nn has no verb for the door the C verb calls, the composition calls the verbs whose doors do the same arithmetic
;; with the same roundings, each named where it stands: the norm and its rotation as two, a grouped product as one product
;; a matrix, the DeltaNet's gates and the attention's output gate as their one-element verbs, the rotary a head at a time.
;; A table's planes are typed here as nn's verbs read them; the scratch is carved as the C verb carves it, in halves.
;; Refused by the boot where the C verb reads what these do not: a rank-1 mask, an attention with no gate or no norms.

;; `count` halves of a plane from its half `start`, typed fp16
(defun (view_halves plane start count)
  (nn__vector__view plane start count nn__vector__datatype__fp16))

;; the input normed by the layer's gain into `normed`, and turned into `turned` unless the pack keeps its residual rotated:
;; the answer is what the projections read. ai_qwen_3's verbs call nn__vector__rmsnorm_hadamard_rotate, one door with the
;; bits of these two.
(defun (normed_input residual gain normed turned width signs_plane rotated)
  (begin (nn__vector__rmsnorm (view_halves residual 0 width) (view_halves gain 0 width) EPSILON (view_halves normed 0 width))
         (if rotated
             normed
             (nn__hadamard__rotate normed signs_plane turned width))))

;; the TurboQuant matrix at `cell` of the table (its codes, its scales after them, its width at `width_cell`) times
;; `input` into `output`, `rows` of `columns`
(defun (project table cell width_cell input output rows columns)
  (nn__turboquant__gemv (nth table cell) (nth table (+ cell 1)) input output rows columns (nth table width_cell)))

;; ⭐ ai_qwen_3__deltanet: the four projections, the gates, the conv, every head's step in one launch, the out projection,
;;   the residual added. The scratch in halves: normed · turned · [mixed · z · a · b] · beta · decay · convolved · core ·
;;   core turned · projected. The four projections are one grouped door in the C verb, here a product each in its order;
;;   the gates nn__matrix__deltanet_gates there, here its one-element verbs (its comment: the same roundings) — the sum and
;;   the softplus into `decay`, e^A_log into `convolved`'s first halves before the conv writes there.
(defun (deltanet_exact residual table into)
  (let ((hidden (nth table 20)) (key_heads (nth table 21)) (value_heads (nth table 22)) (head_dimension (nth table 23))
        (scratch (nth table 19)) (signs_plane (nth table 17))
        (value_width 0) (channels 0) (at 0) (input 0) (mixed 0) (z 0) (a 0) (b 0) (beta 0) (decay 0) (convolved 0)
        (core 0) (core_turned 0) (projected 0))
    (set! value_width (* value_heads head_dimension))
    (set! channels (+ (* 2 (* key_heads head_dimension)) value_width))
    (set! at (* 2 hidden))
    (set! mixed (view_halves scratch at channels))         (set! at (+ at channels))
    (set! z (view_halves scratch at value_width))          (set! at (+ at value_width))
    (set! a (view_halves scratch at value_heads))          (set! at (+ at value_heads))
    (set! b (view_halves scratch at value_heads))          (set! at (+ at value_heads))
    (set! beta (view_halves scratch at value_heads))       (set! at (+ at value_heads))
    (set! decay (view_halves scratch at value_heads))      (set! at (+ at value_heads))
    (set! convolved (view_halves scratch at channels))     (set! at (+ at channels))
    (set! core (view_halves scratch at value_width))       (set! at (+ at value_width))
    (set! core_turned (view_halves scratch at value_width)) (set! at (+ at value_width))
    (set! projected (view_halves scratch at hidden))
    (set! input (normed_input residual (nth table 0) (view_halves scratch 0 hidden) (view_halves scratch hidden hidden) hidden
                              signs_plane ROTATED))
    (project table 1 24 input mixed channels hidden)
    (project table 3 25 input z value_width hidden)
    (project table 5 26 input a value_heads hidden)
    (project table 7 27 input b value_heads hidden)
    (nn__vector__sigmoid b beta)
    (nn__vector__add a (view_halves (nth table 11) 0 value_heads) decay)
    (nn__vector__softplus decay decay)
    (nn__vector__exp (view_halves (nth table 10) 0 value_heads) (view_halves convolved 0 value_heads))
    (nn__vector__pointwise_multiply decay (view_halves convolved 0 value_heads) decay)
    (nn__vector__scale_by_element decay (view_halves (nth table 18) 0 1) 0 decay)
    (nn__deltanet__conv_step (nth table 9) (nth table 16) mixed convolved channels)
    (nn__vector__deltanet_step (nth table 15) convolved z beta decay (nth table 12) core key_heads value_heads
                               head_dimension 'silu)
    (nn__hadamard__rotate core signs_plane core_turned value_width)
    (project table 13 28 core_turned projected hidden value_width)
    (nn__vector__add (view_halves residual 0 hidden) projected (view_halves into 0 hidden))))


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


;; every head's first `rotary` halves turned by the position's angles, `heads` heads `head_dimension` apart from `first`:
;; ai_qwen_3's verbs call nn__matrix__rotate_halves, every head in one launch; nn's verb a program has turns whole heads,
;; so a head at a time, its view `rotary` long — the same pairs, the same angles, the same roundings
(defun (rotary_heads values first heads head_dimension rotary angles_plane)
  (let ((head 0) (angles (nn__vector__view angles_plane 0 rotary nn__vector__datatype__fp32)))
    (while '(< head heads)
           '(let ((turned (view_halves values (+ first (* head head_dimension)) rotary)))
              (nn__vector__rotate_halves turned angles turned rotary)
              (set! head (+ head 1))))
    values))

;; the attention's output gate: each head's gate — the halves after its query in `queries_and_gates` — through its sigmoid
;; into `gates`, then the answer times them into `gated`. ai_qwen_3's verbs call nn__matrix__attention_gate, the sigmoid
;; rounded to a half before the product, as these two round it.
(defun (output_gate attended queries_and_gates gates gated heads head_dimension)
  (let ((head 0))
    (while '(< head heads)
           '(begin (nn__vector__sigmoid (view_halves queries_and_gates (+ (* head (* 2 head_dimension)) head_dimension)
                                                head_dimension)
                                        (view_halves gates (* head head_dimension) head_dimension))
                   (set! head (+ head 1))))
    (nn__vector__pointwise_multiply attended gates gated)))

;; the queries and keys normed a head at a time and turned: the queries from `queries_and_gates` (a head's query, then its
;; gate) into `queries`, the keys from `keys` into `keys_normed` — nn__matrix__rmsnorm over the rows they are, as the C
;; verbs' norm reads them — each then turned by the position's angles
(defun (normed_heads table queries_and_gates queries keys keys_normed query_heads key_value_heads head_dimension rotary
                     angles_plane)
  (begin
    (nn__matrix__rmsnorm (nn__matrix__create_fp16 queries_and_gates query_heads (* 2 head_dimension)) (nth table 9) EPSILON
                         (nn__matrix__create_fp16 queries query_heads head_dimension))
    (rotary_heads queries 0 query_heads head_dimension rotary angles_plane)
    (nn__matrix__rmsnorm (nn__matrix__create_fp16 keys key_value_heads head_dimension) (nth table 10) EPSILON
                         (nn__matrix__create_fp16 keys_normed key_value_heads head_dimension))
    (rotary_heads keys_normed 0 key_value_heads head_dimension rotary angles_plane)))

;; ⭐ ai_qwen_3__attention: the projections (query and gate, key, value — the value straight into its cache row), the
;;   norms and the rotary (the key into its cache row), the attention over rows 0 .. position, the gate, the out
;;   projection, the residual added. The scratch in halves: normed · turned · [queries and gates · keys] · queries · gates
;;   · attended · gated · gated turned · projected. The query's and the key's projections are one grouped door in the C
;;   verb, here a product each.
(defun (full_attention_exact residual table position into)
  (let ((hidden (nth table 17)) (query_heads (nth table 18)) (key_value_heads (nth table 19))
        (head_dimension (nth table 20)) (rotary (nth table 21)) (scratch (nth table 16)) (signs_plane (nth table 15))
        (query_width 0) (key_value_width 0) (at 0) (input 0) (queries_and_gates 0) (keys 0) (queries 0) (gates 0)
        (attended 0) (gated 0) (gated_turned 0) (projected 0) (key_row 0))
    (set! query_width (* query_heads head_dimension))
    (set! key_value_width (* key_value_heads head_dimension))
    (set! at (* 2 hidden))
    (set! queries_and_gates (view_halves scratch at (* 2 query_width)))  (set! at (+ at (* 2 query_width)))
    (set! keys (view_halves scratch at key_value_width))                  (set! at (+ at key_value_width))
    (set! queries (view_halves scratch at query_width))                   (set! at (+ at query_width))
    (set! gates (view_halves scratch at query_width))                     (set! at (+ at query_width))
    (set! attended (view_halves scratch at query_width))                  (set! at (+ at query_width))
    (set! gated (view_halves scratch at query_width))                     (set! at (+ at query_width))
    (set! gated_turned (view_halves scratch at query_width))              (set! at (+ at query_width))
    (set! projected (view_halves scratch at hidden))
    (set! key_row (view_halves (nth table 11) (* position key_value_width) key_value_width))
    (set! input (normed_input residual (nth table 0) (view_halves scratch 0 hidden) (view_halves scratch hidden hidden) hidden
                              signs_plane ROTATED))
    (project table 1 22 input queries_and_gates (* 2 query_width) hidden)
    (project table 3 23 input keys key_value_width hidden)
    (project table 5 24 input (view_halves (nth table 12) (* position key_value_width) key_value_width) key_value_width hidden)
    (normed_heads table queries_and_gates queries keys key_row query_heads key_value_heads head_dimension rotary
                  (nth table 13))
    (nn__vector__attention_decode queries (nth table 11) (nth table 12) (nth table 14) attended query_heads
                                  key_value_heads head_dimension 0 (+ position 1))
    (output_gate attended queries_and_gates gates gated query_heads head_dimension)
    (nn__hadamard__rotate gated signs_plane gated_turned query_width)
    (project table 7 25 gated_turned projected hidden query_width)
    (nn__vector__add (view_halves residual 0 hidden) projected (view_halves into 0 hidden))))

;; a position leaving the hot ring for the warm one, and the one it displaces leaving the warm ring for the cold tier: the
;; warm ring's row `slot` (keys or values, `codes_cell` and the scales after it) decoded into `cooled` and encoded at 4
;; bits into the cold tier's row `place`; then the hot row `hot_row` encoded at 8 bits into the warm ring's `slot`
(defun (warm_row_to_cold table codes_cell cold_cell slot place cooled key_value_heads head_dimension)
  (nn__matrix__convert_tqfp16_tq4
    (nn__matrix__convert_tq8_tqfp16
      (nn__matrix__create_turboquant (view_halves (nth table codes_cell) (* slot (* key_value_heads (sys__int__quotient head_dimension 2)))
                                             (* key_value_heads (sys__int__quotient head_dimension 2)))
                                     (view_halves (nth table (+ codes_cell 1)) (* slot key_value_heads) key_value_heads)
                                     key_value_heads head_dimension nn__matrix__datatype__tq8)
      (nn__matrix__create_tqfp16 cooled key_value_heads head_dimension))
    (nn__matrix__create_turboquant (view_halves (nth table cold_cell) (* place (* key_value_heads (sys__int__quotient head_dimension 4)))
                                           (* key_value_heads (sys__int__quotient head_dimension 4)))
                                   (view_halves (nth table (+ cold_cell 1)) (* place key_value_heads) key_value_heads)
                                   key_value_heads head_dimension nn__matrix__datatype__tq4)))
(defun (hot_row_to_warm table codes_cell hot_row slot key_value_heads head_dimension)
  (nn__matrix__convert_tqfp16_tq8
    (nn__matrix__create_tqfp16 hot_row key_value_heads head_dimension)
    (nn__matrix__create_turboquant (view_halves (nth table codes_cell) (* slot (* key_value_heads (sys__int__quotient head_dimension 2)))
                                           (* key_value_heads (sys__int__quotient head_dimension 2)))
                                   (view_halves (nth table (+ codes_cell 1)) (* slot key_value_heads) key_value_heads)
                                   key_value_heads head_dimension nn__matrix__datatype__tq8)))

;; ⭐ ai_qwen_3__attention_tiered: ai_qwen_3__attention's projections, norms and rotary — the value into the tiers' scratch
;;   rather than a cache row — then the query rotated a head at a time; this key and value rotated into the sink, or into
;;   the hot ring with the row they displace cooled first; a residual a tier merged into the sink's, finished, rotated
;;   back a head at a time; the gate, the out projection, the residual added. The tiers' scratch in halves: four
;;   residuals · the query rotated · the answer rotated · this key · this value · a row cooled.
(defun (full_attention_tiered_exact residual table position into)
  (let ((hidden (nth table 17)) (query_heads (nth table 18)) (key_value_heads (nth table 19))
        (head_dimension (nth table 20)) (rotary (nth table 21)) (scratch (nth table 16)) (signs_plane (nth table 15))
        (tiers (nth table 38)) (sink (nth table 39)) (hot (nth table 40)) (warm (nth table 41))
        (query_width 0) (key_value_width 0) (at 0) (input 0) (queries_and_gates 0) (keys 0) (queries 0) (gates 0)
        (attended 0) (gated 0) (gated_turned 0) (projected 0)
        (residual_halves 0) (sink_residual 0) (hot_residual 0) (warm_residual 0) (cold_residual 0)
        (queries_turned 0) (attended_turned 0) (key_now 0) (value_now 0) (cooled 0)
        (past 0) (in_sink 0) (in_hot 0) (in_warm 0) (in_cold 0) (key_place 0) (value_place 0))
    (set! query_width (* query_heads head_dimension))
    (set! key_value_width (* key_value_heads head_dimension))
    (set! at (* 2 hidden))
    (set! queries_and_gates (view_halves scratch at (* 2 query_width)))  (set! at (+ at (* 2 query_width)))
    (set! keys (view_halves scratch at key_value_width))                  (set! at (+ at key_value_width))
    (set! queries (view_halves scratch at query_width))                   (set! at (+ at query_width))
    (set! gates (view_halves scratch at query_width))                     (set! at (+ at query_width))
    (set! attended (view_halves scratch at query_width))                  (set! at (+ at query_width))
    (set! gated (view_halves scratch at query_width))                     (set! at (+ at query_width))
    (set! gated_turned (view_halves scratch at query_width))              (set! at (+ at query_width))
    (set! projected (view_halves scratch at hidden))
    (set! residual_halves (* 2 (* query_heads (+ head_dimension 2))))
    (set! sink_residual (view_halves tiers 0 residual_halves))
    (set! hot_residual (view_halves tiers residual_halves residual_halves))
    (set! warm_residual (view_halves tiers (* 2 residual_halves) residual_halves))
    (set! cold_residual (view_halves tiers (* 3 residual_halves) residual_halves))
    (set! at (* 4 residual_halves))
    (set! queries_turned (view_halves tiers at query_width))      (set! at (+ at query_width))
    (set! attended_turned (view_halves tiers at query_width))     (set! at (+ at query_width))
    (set! key_now (view_halves tiers at key_value_width))         (set! at (+ at key_value_width))
    (set! value_now (view_halves tiers at key_value_width))       (set! at (+ at key_value_width))
    (set! cooled (view_halves tiers at key_value_width))
    ;; the positions each tier holds, this one in
    (set! past (if (< sink (+ position 1)) (- (+ position 1) sink) 0))
    (set! in_sink (if (< (+ position 1) sink) (+ position 1) sink))
    (set! in_hot (if (< past hot) past hot))
    (set! in_warm (if (< hot past) (if (< (- past hot) warm) (- past hot) warm) 0))
    (set! in_cold (if (< (+ hot warm) past) (- (- past hot) warm) 0))
    ;; ① the projections, the norms and the rotary
    (set! input (normed_input residual (nth table 0) (view_halves scratch 0 hidden) (view_halves scratch hidden hidden) hidden
                              signs_plane ROTATED))
    (project table 1 22 input queries_and_gates (* 2 query_width) hidden)
    (project table 3 23 input keys key_value_width hidden)
    (project table 5 24 input value_now key_value_width hidden)
    (normed_heads table queries_and_gates queries keys key_now query_heads key_value_heads head_dimension rotary
                  (nth table 13))
    ;; ② the query rotated; this key and value rotated into their place, what they displace cooled first
    (nn__hadamard__blocks queries signs_plane queries_turned query_width head_dimension 0)
    (if (< position sink)
        (begin (set! key_place (view_halves (nth table 11) (* position key_value_width) key_value_width))
               (set! value_place (view_halves (nth table 12) (* position key_value_width) key_value_width)))
        (let ((index (- position sink)) (slot 0))
          (set! slot (sys__int__remainder index hot))
          (set! key_place (view_halves (nth table 28) (* slot key_value_width) key_value_width))
          (set! value_place (view_halves (nth table 29) (* slot key_value_width) key_value_width))
          (if (< index hot)
              0
              (let ((leaving (- index hot)) (warm_slot 0))
                (set! warm_slot (sys__int__remainder leaving warm))
                (if (< leaving warm)
                    0
                    (begin (warm_row_to_cold table 30 34 warm_slot (- leaving warm) cooled key_value_heads head_dimension)
                           (warm_row_to_cold table 32 36 warm_slot (- leaving warm) cooled key_value_heads head_dimension)))
                (hot_row_to_warm table 30 key_place warm_slot key_value_heads head_dimension)
                (hot_row_to_warm table 32 value_place warm_slot key_value_heads head_dimension)))))
    (nn__hadamard__blocks key_now signs_plane key_place key_value_width head_dimension 0)
    (nn__hadamard__blocks value_now signs_plane value_place key_value_width head_dimension 0)
    ;; ③ a residual a tier, merged into the first: the sink (never empty), the hot ring, the warm ring, the cold tier
    (nn__vector__attention_residual queries_turned (nth table 11) (nth table 12) (nth table 14) sink_residual
                                    query_heads key_value_heads head_dimension 0 in_sink)
    (if (< 0 in_hot)
        (begin (nn__vector__attention_residual queries_turned (nth table 28) (nth table 29) (nth table 14) hot_residual
                                               query_heads key_value_heads head_dimension 0 in_hot)
               (nn__vector__attention_merge sink_residual hot_residual sink_residual query_heads head_dimension))
        0)
    (if (< 0 in_warm)
        (begin (nn__vector__attention_residual_tq queries_turned (nth table 30) (nth table 31) (nth table 32) (nth table 33)
                                                  (nth table 14) warm_residual query_heads key_value_heads head_dimension 8
                                                  in_warm)
               (nn__vector__attention_merge sink_residual warm_residual sink_residual query_heads head_dimension))
        0)
    (if (< 0 in_cold)
        (begin (nn__vector__attention_residual_tq queries_turned (nth table 34) (nth table 35) (nth table 36) (nth table 37)
                                                  (nth table 14) cold_residual query_heads key_value_heads head_dimension 4
                                                  in_cold)
               (nn__vector__attention_merge sink_residual cold_residual sink_residual query_heads head_dimension))
        0)
    (nn__vector__attention_finish sink_residual attended_turned query_heads head_dimension)
    ;; ④ the answer rotated back a head at a time, then the gate, the rotation and the out projection
    (nn__hadamard__blocks attended_turned signs_plane attended query_width head_dimension 1)
    (output_gate attended queries_and_gates gates gated query_heads head_dimension)
    (nn__hadamard__rotate gated signs_plane gated_turned query_width)
    (project table 7 25 gated_turned projected hidden query_width)
    (nn__vector__add (view_halves residual 0 hidden) projected (view_halves into 0 hidden))))


;; ── the sites as lists of products, bound when the program loads (PRODUCTS) ─────────────────────────────────────────
;; src/docs/design/nn_six_products_contracts.md §2b: each layer's site lowered once, by `bind_products`, into its lists of
;; products — `(nn__products__of contract (sys__node_array__of (sys__node_array__of x W out [steps]) …))` — and the views a token reads — a node array a layer, SITE's cell — so a token's site is a few calls over
;; them. A DeltaNet layer's four projections are one list, the gates their entries' final steps; an attention layer's
;; three projections one list; each layer's out projection one list, the residual its final step. The norms of the
;; heads, the rotary and the output gate are a launch each over every head. Each step rounds where the compositions
;; store, so the sites answer the compositions' bits. The residual is `x` and the answer the buffer the layer's form hands
;; its mixer (`site_into`). Written for the tiered attention, the boot's refusal otherwise.

;; the buffer a layer's mixer answers into: `h` where the layers are dense (①), `h1` where an MLP or the experts follow it
(defun (site_into)
  (if ROUTED h1 (if MIXED h1 h)))

;; the TurboQuant matrix at `cell` of the table (its codes, its scales after them, its width at `width_cell`), `rows` of
;; `columns`
(defun (site_matrix table cell width_cell rows columns)
  (nn__matrix__create_turboquant (nth table cell) (nth table (+ cell 1)) rows columns
                                 (if (< (nth table width_cell) 5) nn__matrix__datatype__tq4 nn__matrix__datatype__tq8)))

;; an out projection's list: `matrix` times `input` onto the residual `residual`, into the layer's answer
(defun (site_out input matrix residual hidden)
  (nn__products__of nn__products__exact
    (sys__node_array__of (sys__node_array__of input matrix (view_halves (site_into) 0 hidden)
                           (sys__node_array__of nn__products__step__round
                                                (sys__node_array__of nn__products__step__bias residual))))))

;; the input normed into `normed` (cell 2) and, unless the pack keeps its residual rotated, turned into cell 3: cells 0 – 4
(defun (site_input table s hidden scratch)
  (begin (sys__node_array__set s 0 (view_halves x 0 hidden))
         (sys__node_array__set s 1 (view_halves (nth table 0) 0 hidden))
         (sys__node_array__set s 2 (view_halves scratch 0 hidden))
         (sys__node_array__set s 3 (view_halves scratch hidden hidden))
         (sys__node_array__set s 4 (if ROTATED (nth s 2) (nth s 3)))))
(defun (normed_site s signs_plane hidden)
  (begin (nn__vector__rmsnorm (nth s 0) (nth s 1) EPSILON (nth s 2))
         (if ROTATED 0 (nn__hadamard__rotate (nth s 2) signs_plane (nth s 3) hidden))))

;; a DeltaNet layer's site: 5 the projections' list · 6 mixed · 7 convolved · 8 z · 9 beta · 10 decay · 11 core · 12 core
;; turned · 13 the out projection's list · 14 channels · 15 the values' width · 16 – 18 the heads and their size · 19
;; hidden · 20 e^A_log
(defun (bind_deltanet table s)
  (let ((hidden (nth table 20)) (key_heads (nth table 21)) (value_heads (nth table 22)) (head_dimension (nth table 23))
        (scratch (nth table 19)) (value_width 0) (channels 0) (at 0))
    (set! value_width (* value_heads head_dimension))
    (set! channels (+ (* 2 (* key_heads head_dimension)) value_width))
    (site_input table s hidden scratch)
    (set! at (* 2 hidden))
    (sys__node_array__set s 6 (view_halves scratch at channels))       (set! at (+ at channels))
    (sys__node_array__set s 8 (view_halves scratch at value_width))    (set! at (+ at value_width))
    (set! at (+ at (* 2 value_heads)))                                   ; a and b: the gates' steps read them in registers
    (sys__node_array__set s 9 (view_halves scratch at value_heads))    (set! at (+ at value_heads))
    (sys__node_array__set s 10 (view_halves scratch at value_heads))   (set! at (+ at value_heads))
    (sys__node_array__set s 7 (view_halves scratch at channels))       (set! at (+ at channels))
    (sys__node_array__set s 11 (view_halves scratch at value_width))   (set! at (+ at value_width))
    (sys__node_array__set s 12 (view_halves scratch at value_width))
    (sys__node_array__set s 14 channels) (sys__node_array__set s 15 value_width) (sys__node_array__set s 16 key_heads)
    (sys__node_array__set s 17 value_heads) (sys__node_array__set s 18 head_dimension) (sys__node_array__set s 19 hidden)
    (sys__node_array__set s 20 (nn__vector__getnew value_heads nn__vector__datatype__fp16))
    (nn__vector__exp (view_halves (nth table 10) 0 value_heads) (nth s 20))
    ;; the four projections: mixed, z, decay = (softplus(a + dt_bias) · e^A_log) · the table's scale, β = σ(b)
    (sys__node_array__set s 5
      (nn__products__of nn__products__exact
        (sys__node_array__of
          (sys__node_array__of (nth s 4) (site_matrix table 1 24 channels hidden) (nth s 6))
          (sys__node_array__of (nth s 4) (site_matrix table 3 25 value_width hidden) (nth s 8))
          (sys__node_array__of (nth s 4) (site_matrix table 5 26 value_heads hidden) (nth s 10)
            (sys__node_array__of nn__products__step__round
                                 (sys__node_array__of nn__products__step__bias (view_halves (nth table 11) 0 value_heads))
                                 nn__products__step__round nn__products__step__softplus nn__products__step__round
                                 (sys__node_array__of nn__products__step__scale_feature (nth s 20))
                                 nn__products__step__round
                                 (sys__node_array__of nn__products__step__scale_position (view_halves (nth table 18) 0 1))))
          (sys__node_array__of (nth s 4) (site_matrix table 7 27 value_heads hidden) (nth s 9)
            (sys__node_array__of nn__products__step__round nn__products__step__sigmoid)))))
    ;; the out projection onto the residual
    (sys__node_array__set s 13 (site_out (nth s 12) (site_matrix table 13 28 hidden value_width) (nth s 0) hidden))))

;; ⭐ ai_qwen_3__deltanet as lists: the norm, the projections and their gates in one launch, the conv, every head's step,
;;   the rotation, the out projection and its residual in one launch
(defun (deltanet_products table s)
  (begin (normed_site s (nth table 17) (nth s 19))
         (nn__products__run (nth s 5))
         (nn__deltanet__conv_step (nth table 9) (nth table 16) (nth s 6) (nth s 7) (nth s 14))
         (nn__vector__deltanet_step (nth table 15) (nth s 7) (nth s 8) (nth s 9) (nth s 10) (nth table 12) (nth s 11)
                                    (nth s 16) (nth s 17) (nth s 18) 'silu)
         (nn__hadamard__rotate (nth s 11) (nth table 17) (nth s 12) (nth s 15))
         (nn__products__run (nth s 13))))

;; an attention layer's site (tiered): 5 the projections' list · 6 queries and gates · 7 keys · 8 queries · 9 this key ·
;; 10 – 13 the queries and the keys as matrices of heads, before and after their norms · 14 the angles · 15 the query
;; rotated · 16 the answer rotated · 17 this value · 18 a row cooled, its key and its value · 19 – 22 a residual a tier ·
;; 23 attended · 24 gated · 25 gated turned · 26 the out projection's list · 27 the queries' width · 28 the keys' · 29 the
;; query heads · 30 the key-value heads · 31 a head's size · 32 the rotary's · 33 hidden · 34 the signs (a head's
;; rotation) · 36 – 39 the tiers' caches: the sink, the hot ring, the warm ring, the cold tier — each a cache that
;; counts the positions it holds (▶ nn's `nn__kv_cache`), so a token computes no count and makes no view
(defun (bind_attention table s)
  (let ((hidden (nth table 17)) (query_heads (nth table 18)) (key_value_heads (nth table 19))
        (head_dimension (nth table 20)) (rotary (nth table 21)) (scratch (nth table 16)) (tiers (nth table 38))
        (query_width 0) (key_value_width 0) (at 0) (residual_halves 0))
    (set! query_width (* query_heads head_dimension))
    (set! key_value_width (* key_value_heads head_dimension))
    (site_input table s hidden scratch)
    (set! at (* 2 hidden))
    (sys__node_array__set s 6 (view_halves scratch at (* 2 query_width)))  (set! at (+ at (* 2 query_width)))
    (sys__node_array__set s 7 (view_halves scratch at key_value_width))    (set! at (+ at key_value_width))
    (sys__node_array__set s 8 (view_halves scratch at query_width))        (set! at (+ at query_width))
    (set! at (+ at query_width))                                             ; the gates: the gate's one launch keeps them
    (sys__node_array__set s 23 (view_halves scratch at query_width))       (set! at (+ at query_width))
    (sys__node_array__set s 24 (view_halves scratch at query_width))       (set! at (+ at query_width))
    (sys__node_array__set s 25 (view_halves scratch at query_width))
    (set! residual_halves (* 2 (* query_heads (+ head_dimension 2))))
    (sys__node_array__set s 19 (view_halves tiers 0 residual_halves))
    (sys__node_array__set s 20 (view_halves tiers residual_halves residual_halves))
    (sys__node_array__set s 21 (view_halves tiers (* 2 residual_halves) residual_halves))
    (sys__node_array__set s 22 (view_halves tiers (* 3 residual_halves) residual_halves))
    (set! at (* 4 residual_halves))
    (sys__node_array__set s 15 (view_halves tiers at query_width))      (set! at (+ at query_width))
    (sys__node_array__set s 16 (view_halves tiers at query_width))      (set! at (+ at query_width))
    (sys__node_array__set s 9 (view_halves tiers at key_value_width))   (set! at (+ at key_value_width))
    (sys__node_array__set s 17 (view_halves tiers at key_value_width))  (set! at (+ at key_value_width))
    (sys__node_array__set s 18 (view_halves tiers at (* 2 key_value_width)))
    (sys__node_array__set s 34 (nth table 15))
    (sys__node_array__set s 10 (nn__matrix__create_fp16 (nth s 6) query_heads (* 2 head_dimension)))
    (sys__node_array__set s 11 (nn__matrix__create_fp16 (nth s 8) query_heads head_dimension))
    (sys__node_array__set s 12 (nn__matrix__create_fp16 (nth s 7) key_value_heads head_dimension))
    (sys__node_array__set s 13 (nn__matrix__create_fp16 (nth s 9) key_value_heads head_dimension))
    (sys__node_array__set s 14 (nn__vector__view (nth table 13) 0 rotary nn__vector__datatype__fp32))
    (sys__node_array__set s 27 query_width) (sys__node_array__set s 28 key_value_width)
    (sys__node_array__set s 29 query_heads) (sys__node_array__set s 30 key_value_heads)
    (sys__node_array__set s 31 head_dimension) (sys__node_array__set s 32 rotary) (sys__node_array__set s 33 hidden)
    ;; the tiers' caches over the table's planes: the sink and the hot ring in halves, the warm ring at 8 bits, the cold
    ;; tier at 4 — a position's key and value rows each `key_value_heads` rows of a head
    (sys__node_array__set s 36 (nn__kv_cache__create (nth table 11) (nth table 12) 0 0 nn__matrix__datatype__fp16
                                                     (nth table 39) key_value_heads head_dimension 0))
    (sys__node_array__set s 37 (nn__kv_cache__create (nth table 28) (nth table 29) 0 0 nn__matrix__datatype__fp16
                                                     (nth table 40) key_value_heads head_dimension 1))
    (sys__node_array__set s 38 (nn__kv_cache__create (nth table 30) (nth table 32) (nth table 31) (nth table 33)
                                                     nn__matrix__datatype__tq8 (nth table 41) key_value_heads head_dimension 1))
    (sys__node_array__set s 39 (nn__kv_cache__create (nth table 34) (nth table 36) (nth table 35) (nth table 37)
                                                     nn__matrix__datatype__tq4 COLD key_value_heads head_dimension 0))
    (if ATTENTION_LISTS (bind_attention_lists table s) 0)
    ;; the projections: the queries and their gates, the key, the value into the tiers' scratch
    (sys__node_array__set s 5
      (nn__products__of nn__products__exact
        (sys__node_array__of (sys__node_array__of (nth s 4) (site_matrix table 1 22 (* 2 query_width) hidden) (nth s 6))
                             (sys__node_array__of (nth s 4) (site_matrix table 3 23 key_value_width hidden) (nth s 7))
                             (sys__node_array__of (nth s 4) (site_matrix table 5 24 key_value_width hidden) (nth s 17)))))
    ;; the out projection onto the residual
    (sys__node_array__set s 26 (site_out (nth s 25) (site_matrix table 7 25 hidden query_width) (nth s 0) hidden))))

;; ── attention as lists over the tiers' caches (ATTENTION_LISTS, v4 part 2 block 5) ────────────────────────────────
;; A tier's two lists, made once over its cache: the scores — each key-value head's group of query heads (rows) against its
;; keys, times 1/√d (the fp32 `scale` step, ⚖ 2026-12-24 part 2's ruling 4), then the softmax's first half into the tier's residual (`softmax_partial`) — and
;; the mix — those weights against its values, the positions the summed axis (`transposed`), into the residual's sums;
;; one entry a key-value head, each causal over the cache, so a chunk of one position reads every position the cache
;; holds. Each a GEMM of the group's rows. Cells 40 – 43 the tiers' scores, 44 – 47 their mixes; a tier of no capacity none.
;; The weights a tier's scores leave for its mix are every layer's (ATTENTION_SHARED, cell `tier`): the layers run one after
;; another, and one a tier is enough. They are carved from the program's own region (cell 4, ATTENTION_REGION_BYTES reserved
;; at the first tier, ⚖ 2026-12-24 part 2's ruling 5), not taken from the buffer classes, so a long context's tier is a carve
;; as long as it, never a class that must hold it.
(defun (attention_region)
  (begin (if (eq? (nth ATTENTION_SHARED 4) 0)
             (sys__node_array__set ATTENTION_SHARED 4
               (if ATTENTION_ON_PROCESSOR
                   (sys__memory__reserve sys__memory__class__host_ram 0 ATTENTION_REGION_BYTES sys__memory__option__interleave)
                   (sys__memory__reserve sys__memory__class__card ATTENTION_DEVICE ATTENTION_REGION_BYTES 0)))
             0)
         (nth ATTENTION_SHARED 4)))
;; a tier's weights, `halves` of them, carved from the region on 4 KiB (▶ qwen3_5.py `_attention_region_bytes`)
(defun (attention_carve halves)
  (nn__vector__view (sys__memory__carve (attention_region) (* 4096 (sys__int__quotient (+ (* 2 halves) 4095) 4096)))
                    0 halves nn__vector__datatype__fp16))
(defun (bind_tier_lists s tier capacity)
  (let ((cache (nth s (+ 36 tier))) (query_heads (nth s 29)) (key_value_heads (nth s 30)) (head_dimension (nth s 31))
        (group 0) (residual_floats 0) (weights 0) (state 0) (scores 0) (mix 0) (head 0) (rows 0))
    (set! group (sys__int__quotient query_heads key_value_heads))
    (set! residual_floats (+ head_dimension 2))
    (if (eq? (nth ATTENTION_SHARED tier) 0)
        (sys__node_array__set ATTENTION_SHARED tier (attention_carve (* query_heads capacity)))
        0)
    (set! weights (nth ATTENTION_SHARED tier))
    (set! state (nn__matrix__create_fp32 (nth s (+ 19 tier)) query_heads residual_floats))
    (set! scores (sys__object__create sys__node_array key_value_heads))
    (set! mix (sys__object__create sys__node_array key_value_heads))
    (while '(< head key_value_heads)
           '(begin
              (set! rows (nn__matrix__create_fp16 (view_halves weights (* head (* group capacity)) (* group capacity)) group capacity))
              (sys__node_array__set scores head
                (sys__node_array__of
                  (nn__matrix__create_fp16 (view_halves (nth s 15) (* head (* group head_dimension)) (* group head_dimension))
                                           group head_dimension)
                  (nn__kv_cache__keys cache head) rows
                  (sys__node_array__of (sys__node_array__of nn__products__step__scale ATTENTION_SCALE)
                                       (sys__node_array__of nn__products__step__softmax_partial
                                                            (nn__matrix__view state (* head group) group 0 residual_floats))
                                       (sys__node_array__of nn__products__mode__causal cache group))))
              (sys__node_array__set mix head
                (sys__node_array__of
                  rows (nn__kv_cache__values cache head) (nn__matrix__view state (* head group) group 2 head_dimension)
                  (sys__node_array__of (sys__node_array__of nn__products__mode__transposed 0)
                                       (sys__node_array__of nn__products__mode__causal cache group))))
              (set! head (+ head 1))))
    (sys__node_array__set s (+ 40 tier) (nn__products__of nn__products__exact scores))
    (sys__node_array__set s (+ 44 tier) (nn__products__of nn__products__exact mix))))
(defun (bind_attention_lists table s)
  (begin (bind_tier_lists s 0 (nth table 39))
         (bind_tier_lists s 1 (nth table 40))
         (bind_tier_lists s 2 (nth table 41))
         (if (< 0 COLD) (bind_tier_lists s 3 COLD) 0)))
;; a tier's residual: its scores, then its mix
(defun (attention_tier s tier)
  (begin (nn__products__run (nth s (+ 40 tier))) (nn__products__run (nth s (+ 44 tier)))))
;; ③ as lists: the sink's residual (never empty), then each tier that holds a position merged into it, in the tiers' order
(defun (attention_lists s query_heads head_dimension)
  (begin (attention_tier s 0)
         (if (< 0 (nn__kv_cache__length (nth s 37)))
             (begin (attention_tier s 1) (nn__vector__attention_merge (nth s 19) (nth s 20) (nth s 19) query_heads head_dimension)) 0)
         (if (< 0 (nn__kv_cache__length (nth s 38)))
             (begin (attention_tier s 2) (nn__vector__attention_merge (nth s 19) (nth s 21) (nth s 19) query_heads head_dimension)) 0)
         (if (< 0 (nn__kv_cache__length (nth s 39)))
             (begin (attention_tier s 3) (nn__vector__attention_merge (nth s 19) (nth s 22) (nth s 19) query_heads head_dimension)) 0)
         (nn__vector__attention_finish (nth s 19) (nth s 16) query_heads head_dimension)))

;; a layer's tiers counted as holding `positions`, a prompt's rows written by ai_qwen_3's rows verb or none: the sink
;; first, each tier the positions the one before did not take
(defun (hold_tiers s positions)
  (nn__kv_cache__hold (nth s 39) (nn__kv_cache__hold (nth s 38) (nn__kv_cache__hold (nth s 37) (nn__kv_cache__hold (nth s 36) positions)))))

;; this position's key and value, rotated as they are written, into the sink while it has room, else into the hot ring
;; — its oldest row given to the warm ring first where it is full, and the warm ring's oldest to the cold tier where that
;; is full too
(defun (store_key_value s)
  (let ((hot (nth s 37)) (warm (nth s 38)))
    (if (nn__kv_cache__full (nth s 36))
        (begin (if (nn__kv_cache__full hot)
                   (begin (if (nn__kv_cache__full warm) (nn__kv_cache__spill warm (nth s 39) (nth s 18)) 0)
                          (nn__kv_cache__spill hot warm (nth s 18)))
                   0)
               (nn__kv_cache__write hot (nth s 9) (nth s 17) (nth s 34)))
        (nn__kv_cache__write (nth s 36) (nth s 9) (nth s 17) (nth s 34)))))

;; ⭐ ai_qwen_3__attention_tiered as lists: the norm, the three projections in one launch, the heads' norms and their
;;   rotary a launch each, then the tiers as the composition walks them, each over the positions its cache holds, the gate
;;   in one launch, the rotation, the out projection and its residual in one launch
(defun (attention_products table s)
  (let ((query_heads (nth s 29)) (key_value_heads (nth s 30)) (head_dimension (nth s 31)) (rotary (nth s 32))
        (signs_plane (nth table 15)) (in_tier 0))
    ;; ① the projections, the norms and the rotary
    (normed_site s signs_plane (nth s 33))
    (nn__products__run (nth s 5))
    (nn__matrix__rmsnorm (nth s 10) (nth table 9) EPSILON (nth s 11))
    (nn__vector__rotate_halves_heads (nth s 8) (nth s 14) (nth s 8) head_dimension rotary)
    (nn__matrix__rmsnorm (nth s 12) (nth table 10) EPSILON (nth s 13))
    (nn__vector__rotate_halves_heads (nth s 9) (nth s 14) (nth s 9) head_dimension rotary)
    ;; ② the query rotated; this key and value stored in their tier, rotated as they are written
    (nn__hadamard__blocks (nth s 8) signs_plane (nth s 15) (nth s 27) head_dimension 0)
    (store_key_value s)
    ;; ③ a residual a tier, merged into the first: the sink (never empty), the hot ring, the warm ring, the cold tier —
    ;;   as lists (ATTENTION_LISTS), or each tier's attention verb
    (if ATTENTION_LISTS
        (attention_lists s query_heads head_dimension)
        (begin
            (nn__vector__attention_residual (nth s 15) (nth table 11) (nth table 12) (nth table 14) (nth s 19)
                                            query_heads key_value_heads head_dimension 0 (nn__kv_cache__length (nth s 36)))
            (set! in_tier (nn__kv_cache__length (nth s 37)))
            (if (< 0 in_tier)
                (begin (nn__vector__attention_residual (nth s 15) (nth table 28) (nth table 29) (nth table 14) (nth s 20)
                                                       query_heads key_value_heads head_dimension 0 in_tier)
                       (nn__vector__attention_merge (nth s 19) (nth s 20) (nth s 19) query_heads head_dimension))
                0)
            (set! in_tier (nn__kv_cache__length (nth s 38)))
            (if (< 0 in_tier)
                (begin (nn__vector__attention_residual_tq (nth s 15) (nth table 30) (nth table 31) (nth table 32) (nth table 33)
                                                          (nth table 14) (nth s 21) query_heads key_value_heads head_dimension 8
                                                          in_tier)
                       (nn__vector__attention_merge (nth s 19) (nth s 21) (nth s 19) query_heads head_dimension))
                0)
            (set! in_tier (nn__kv_cache__length (nth s 39)))
            (if (< 0 in_tier)
                (begin (nn__vector__attention_residual_tq (nth s 15) (nth table 34) (nth table 35) (nth table 36) (nth table 37)
                                                          (nth table 14) (nth s 22) query_heads key_value_heads head_dimension 4
                                                          in_tier)
                       (nn__vector__attention_merge (nth s 19) (nth s 22) (nth s 19) query_heads head_dimension))
                0)
            (nn__vector__attention_finish (nth s 19) (nth s 16) query_heads head_dimension)))
    ;; ④ the answer rotated back a head at a time, then the gate, the rotation and the out projection with its residual
    (nn__hadamard__blocks (nth s 16) signs_plane (nth s 23) (nth s 27) head_dimension 1)
    (nn__vector__attention_gate (nth s 23) (nth s 6) (nth s 24) query_heads head_dimension)
    (nn__hadamard__rotate (nth s 24) signs_plane (nth s 25) (nth s 27))
    (nn__products__run (nth s 26))))

;; every layer's site lowered into its lists, once, after the program is defined (▶ qwen3_5.py `load_after_program`)
(defun (bind_products)
  (let ((i 0))
    (while '(< i RUN)
           '(begin (if (nth DELTANET i)
                       (bind_deltanet (nth MIXER i) (nth SITE i))
                       (bind_attention (nth MIXER i) (nth SITE i)))
                   (set! i (+ i 1))))
    (< 0 1)))


;; ── a layer's mixer, writing what the MLP reads into `into` ─────────────────────────────────────────────────────────
(if PRODUCTS
    (defun (mixer i pos into)                          ; the sites as lists of products: `x` into `site_into`, as bound
      (if (nth DELTANET i)
          (deltanet_products (nth MIXER i) (nth SITE i))
          (attention_products (nth MIXER i) (nth SITE i))))
(if COMPOSED
    (defun (mixer i pos into)                          ; the sites, as the file's opening binds them
      (if (nth DELTANET i)
          (deltanet_layer x (nth MIXER i) into)
          (full_attention_layer x (nth MIXER i) pos into)))
    (if TIERED
        (defun (mixer i pos into)
          (if (nth DELTANET i)
              (ai_qwen_3__deltanet x (nth MIXER i) into)
              (ai_qwen_3__attention_tiered x (nth MIXER i) pos into)))
        (defun (mixer i pos into)
          (if (nth DELTANET i)
              (ai_qwen_3__deltanet x (nth MIXER i) into)
              (ai_qwen_3__attention x (nth MIXER i) pos into))))))

(if TIERED
    (defun (mixer_rows i first n)                      ; with PRODUCTS the site's caches then count the rows the verb wrote
      (if (nth DELTANET i)
          (ai_qwen_3__deltanet_rows xs (nth MIXER_ROWS i) h1s n)
          (begin (ai_qwen_3__attention_tiered_rows xs (nth MIXER_ROWS i) first h1s n)
                 (if PRODUCTS (hold_tiers (nth SITE i) (+ first n)) 0)
                 h1s)))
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
;; ⭐ A TOKEN'S, AND A CHUNK'S, DEFERRED HOLDS are released by llm_base's `after_token` and `after_chunk`, which its
;;   `position` and `rows` run after `decode` and `decode_rows` (▶ lisp/llm_base.lisp)
(defun (layers pos)
  (let ((i 0))
    (while '(< i RUN) '(begin (layer i pos) (set! i (+ i 1))))
    (type x)))

(defun (decode_rows first n)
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
                (begin (ai_qwen_3__attention_tiered_rows xs_v (nth MIXER_ROWS i) first h1s_v n)
                       (if PRODUCTS (hold_tiers (nth SITE i) (+ first n)) 0)
                       h1s_v)))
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

;; a token at its position: its embedding, the angles, the layers — llm_base's `decode` (▶ lisp/llm_base.lisp `position`)
(defun (decode tok pos)
  (begin (embed tok) (nn__vector__rope_angles cs pos THETA ROTARY) (layers pos)))


;; ── a conversation from nothing ─────────────────────────────────────────────────────────────────────────────────────
;; `(reset)`: every DeltaNet layer's state and its convolution's window to zero — the slot of the seat whose view runs
;; it, on the worker that runs it, so each card of a group zeroes its own. An attention layer's cache needs nothing: a
;; position reads only the rows it has written — but a site's caches (PRODUCTS) count their positions, so they hold none.
(defun (state_half i half_at half_bytes)                ; layer `i`'s state, one half of its slot, as the bytes it holds
  (nn__vector__view (nn__element_cache__view (nth LAYER i) STATE_TABLE STATE_SLOT half_at half_bytes)
                    0 half_bytes nn__vector__datatype__byte))
(defun (reset)
  (let ((i 0))
    (while '(< i RUN)
           '(begin (if (nth DELTANET i)
                       (begin (nn__vector__zero (state_half i STATE_UP_AT STATE_UP_BYTES))
                              (nn__vector__zero (state_half i STATE_DOWN_AT STATE_DOWN_BYTES)))
                       (if PRODUCTS (hold_tiers (nth SITE i) 0) 0))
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
