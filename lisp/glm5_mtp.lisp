;; GLM 5.3's MTP LAYER AND A DRAFT'S CHECK — read after glm5.lisp and glm5_cpu.lisp where the boot holds the MTP layer
;; (glm5.py's `mtp`), and only on one card with its experts on the sockets.
;;
;; What the boot binds for it, beside glm5.lisp's (▶ glm5.py `_mtp_bindings`):
;;   the MTP layer   MTP_ENORM MTP_HNORM MTP_HEAD_NORM (its norms' gains), MTP_EH_DATA MTP_EH_LUT MTP_EH_ROWS MTP_EH_COLS
;;                   MTP_EH_BITS (its eh_proj, lossless where MTP_EH_BITS is 16), MTP_HIDDEN (the head's state a draft reads)
;;   a layer each    MOB (the MoE site's table for the check's second position), KB_S KB_W (a KDA layer's state and window
;;                   kept after the first position) and KDA_S KDA_W (the layer's state and window themselves)
;;   a socket each   DRAFT_ASKED (its answer to the second position's share), ROUTED2_INTO (where that share lands)
;;   the buffers     mcat mcatr mres mhn mhnr · streams2 handed_input2 routed2 picks2 hnA hnB CHECK


;; ── the MTP layer: `(mtp tok pos)` the greedy draft of the token after `tok` ───────────────────────────────────────
;; At position `pos` of its own cache, `tok` the token at `pos + 1` and the model's hidden at `pos` the head's state the
;; last `(logits)` left (MTP_HIDDEN). Its MoE is the layers' own sockets and tier, at the MTP layer's place in the arrays
;; (RUN). ⛳ It leaves its logits in `logits_h`: the model's head is read first.
(defun (mtp_input tok hid)
  (begin (embed_e tok)
         (nn__vector__rmsnorm e MTP_ENORM EPSILON (nn__vector__view mcat 0 HIDDEN))
         (nn__vector__rmsnorm hid MTP_HNORM EPSILON (nn__vector__view mcat HIDDEN HIDDEN))
         (nn__hadamard__rotate mcat signs mcatr (* 2 HIDDEN))
         (if (eq? MTP_EH_BITS 16)
             (nn__expert__multiply_fp16 MTP_EH_DATA mcatr mres MTP_EH_ROWS MTP_EH_COLS)
             (nn__turboquant__gemv MTP_EH_DATA MTP_EH_LUT mcatr mres MTP_EH_ROWS MTP_EH_COLS MTP_EH_BITS))
         (type mres)))

;; the layer alone — what a prompt's positions give it, its cache's row written, no draft read
(defun (mtp_cache_from tok pos hid)
  (let ((i RUN) (s 0))
    (mtp_input tok hid)
    (ai_z__glm_5_3__mla mres (nth AT i) pos)
    (ai_z__glm_5_3__route mres (nth MO i) handed_input picks)
    (if CARD_TIER (ai_z__glm_5_3__experts handed_input picks (nth EXK i) routed_k nn__expert_tier) 0)
    (sockets_start i xf)
    (ai_z__glm_5_3__shared handed_input (nth MO i))
    (while '(< s SOCKETS) '(begin (sys__answer__wait (nth ASKED s)) (set! s (+ s 1))))
    (if CARD_TIER (nn__expert_tier__written nn__expert_tier) 0)
    (sockets_sum)
    (if CARD_TIER (nn__vector__add routed routed_k routed) 0)
    (ai_z__glm_5_3__close mres (nth MO i) routed)
    (type mres)))

(defun (mtp_logits_from tok pos hid)
  (begin (mtp_cache_from tok pos hid)
         (nn__vector__rmsnorm mres MTP_HEAD_NORM EPSILON mhn)
         (nn__hadamard__rotate mhn signs mhnr HIDDEN)
         (nn__turboquant__gemv HEAD_CODES HEAD_SCALES mhnr logits_h VOCAB HIDDEN HEAD_BITS)
         (type mhn)))

;; a prompt row's head state — the streams' mean, the final norm — into hnB, as `(logits)` leaves it for a position
(if (< 0 CH)
    (defun (row_hidden r)
      (let ((j 2))
        (nn__vector__add (nn__vector__view srows (* r (* MULT HIDDEN)) HIDDEN) (nn__vector__view srows (+ (* r (* MULT HIDDEN)) HIDDEN) HIDDEN) hm)
        (while '(< j MULT)
               '(begin (nn__vector__add hm (nn__vector__view srows (+ (* r (* MULT HIDDEN)) (* j HIDDEN)) HIDDEN) hm) (set! j (+ j 1))))
        (nn__vector__scale hm MEAN hm)
        (nn__vector__rmsnorm hm fnw EPSILON hn)
        (nn__vector__copy MTP_HIDDEN hnB)
        (type hnB)))
    (< 0 1))

(defun (mtp_logits tok pos)
  (mtp_logits_from tok pos MTP_HIDDEN))

(defun (mtp_from tok pos hid)
  (begin (mtp_logits_from tok pos hid) (nn__result__argmax logits_h res) (nn__result__read res)))

(defun (mtp tok pos)
  (mtp_from tok pos MTP_HIDDEN))


;; ── a draft's check, two positions a layer ──────────────────────────────────────────────────────────────────────
;; ⚖ 2026-10-19: *"a lisp rewrite to do two straight experts compute in a row rather than verbs"*. `(check a b p q)`: the
;; token `a` at `p` and the draft `b` at `q` = p + 1 through every layer — each layer's attention for `p` then `q` (a KDA
;; layer's state and window kept between the two), both MoE routers, each socket handed `p`'s experts and then `q`'s (▶
;; glm5_cpu.lisp `xfp`, `xfq`), each answered as the buffer it computed into, while the card runs both shared experts, both
;; closes — then both heads: CHECK holds the greedy token after each, hnA and hnB the head's state at each (what the MTP
;; layer reads). `(restore)` gives each KDA layer its state as it was after `p`. ⛳ An MLA layer needs nothing given back:
;; a position reads only rows it has written, and `q`'s row is written again when `q` is run for real.
(defun (embed2 tok)
  (let ((j 0))
    (embed_e tok)
    (while '(< j MULT) '(begin (nn__vector__add e zero_h (nn__vector__view streams2 (* j HIDDEN) HIDDEN)) (set! j (+ j 1))))
    (type e)))

(defun (ck i p q)
  (let ((s 0))
    (if (nth KDA i)
        (begin (ai_z__glm_5_3__kda streams (nth AT i))
               (nn__vector__copy (nth KDA_S i) (nth KB_S i))
               (nn__vector__copy (nth KDA_W i) (nth KB_W i))
               (ai_z__glm_5_3__kda streams2 (nth AT i)))
        (begin (ai_z__glm_5_3__mla streams (nth AT i) p) (ai_z__glm_5_3__mla streams2 (nth AT i) q)))
    (if (nth MOE i)
        (begin (ai_z__glm_5_3__route streams (nth MO i) handed_input picks)
               (ai_z__glm_5_3__route streams2 (nth MOB i) handed_input2 picks2)
               (sys__node_array__set HERE 0 i)
               ;; every socket asked for `p`'s experts, then every socket for `q`'s: each answer the buffer of one
               ;;   position's share, waited on as it is copied across
               (while '(< s SOCKETS)
                      '(begin (sys__node_array__set ASKED s (sys__scheduler__add (nth SOCKET s) names xfp)) (set! s (+ s 1))))
               (set! s 0)
               (while '(< s SOCKETS)
                      '(begin (sys__node_array__set DRAFT_ASKED s (sys__scheduler__add (nth SOCKET s) names xfq)) (set! s (+ s 1))))
               (ai_z__glm_5_3__shared handed_input (nth MO i))
               (ai_z__glm_5_3__shared handed_input2 (nth MOB i))
               (set! s 0)
               (while '(< s SOCKETS)
                      '(begin (nn__buffer__copy (sys__answer__wait (nth ASKED s)) (nth ROUTED_INTO s) HIDDEN_BYTES)
                              (nn__buffer__copy (sys__answer__wait (nth DRAFT_ASKED s)) (nth ROUTED2_INTO s) HIDDEN_BYTES)
                              (if (< 0 s)
                                  (begin (nn__vector__add routed (nth ROUTED_INTO s) routed)
                                         (nn__vector__add routed2 (nth ROUTED2_INTO s) routed2))
                                  0)
                              (set! s (+ s 1))))
               (ai_z__glm_5_3__close streams (nth MO i) routed)
               (ai_z__glm_5_3__close streams2 (nth MOB i) routed2))
        (begin (ai_z__glm_5_3__mlp streams (nth ML i)) (ai_z__glm_5_3__mlp streams2 (nth ML i))))
    (type streams)))

;; a head over the streams `buf`: its greedy token into CHECK's cell `cell`, its state kept in `keep`
(defun (check_head buf cell keep)
  (let ((j 2))
    (nn__vector__add (nn__vector__view buf 0 HIDDEN) (nn__vector__view buf HIDDEN HIDDEN) hm)
    (while '(< j MULT) '(begin (nn__vector__add hm (nn__vector__view buf (* j HIDDEN) HIDDEN) hm) (set! j (+ j 1))))
    (nn__vector__scale hm MEAN hm)
    (nn__vector__rmsnorm hm fnw EPSILON hn)
    (nn__hadamard__rotate hn signs hnr HIDDEN)
    (nn__turboquant__gemv HEAD_CODES HEAD_SCALES hnr logits_h VOCAB HIDDEN HEAD_BITS)
    (nn__result__argmax logits_h res)
    (sys__node_array__set CHECK cell (nn__result__read res))
    (nn__vector__copy MTP_HIDDEN keep)))

(defun (check_heads)
  (begin (check_head streams 0 hnA) (check_head streams2 1 hnB) (type hnB)))

(defun (check a b p q)
  (let ((i 0))
    (embed a)
    (embed2 b)
    (while '(< i RUN) '(begin (ck i p q) (set! i (+ i 1))))
    (check_heads)
    (type streams)))

(defun (restore)
  (let ((i 0))
    (while '(< i RUN)
           '(begin (if (nth KDA i) (begin (nn__vector__copy (nth KB_S i) (nth KDA_S i)) (nn__vector__copy (nth KB_W i) (nth KDA_W i))) 0)
                   (set! i (+ i 1))))
    (type streams)))
