;; ERNIE 5.5 OVER SEVERAL CARDS — THE EXPERTS' TIERS A TENSOR-PARALLEL GROUP'S. Read after ernie5.lisp when the boot
;; asks for it (▶ ernie5.py `tensor_parallel`), and it redefines `experts`: card 0 holds the model and a tier, every
;; other card a tier alone. A layer's picks are shared out among the cards that hold them, the rest the CPU's (▶ nn's
;; `nn__expert_tier__visit_group`: every card visits its own tier, the cards trade what each holds, and each computes
;; its share); every card sums its own, card 0 adds the CPU's to its, and the group's reduce is the layer's sum.
;;
;; What the boot binds besides ernie5.lisp's (▶ ernie5.py `_tier`):
;;   CARDS GROUP          how many cards, and their group's number
;;   TP_ASKED             a node array, a cell a card: what its closure form was asked as
;;   HANDED_INPUT_OF PICKS_OF ROUTED_OF EXPERTS_TIER_OF
;;                        a card's own buffers and tables, an array indexed by its worker: a closure form names them
;;                        through
;;                        (sys__worker__id), as it cannot call a procedure

;; ── every other card: card 0's handed input copied across, its share of the picks summed, the group's reduce ─────────────────
(closure_form tp_experts
  (begin (nn__buffer__copy handed_input (nth HANDED_INPUT_OF (sys__worker__id)) HANDED_INPUT_BYTES)
         (ai_baidu__ernie_5_5__experts (nth HANDED_INPUT_OF (sys__worker__id)) (nth PICKS_OF (sys__worker__id))
                                       (nth (nth EXPERTS_TIER_OF (sys__worker__id)) (nth HERE 0))
                                       (nth ROUTED_OF (sys__worker__id)) nn__expert_tier)
         (nn__vector__partials_reduce GROUP (nth ROUTED_OF (sys__worker__id)) (nth ROUTED_OF (sys__worker__id)) LATENT)))

;; a position's picks into every other card's own cells: a visit marks the picks some card holds in its card's
(defun (share_picks)
  (let ((card 1) (pick 0))
    (while '(< card CARDS)
           '(begin (set! pick 0)
                   (while '(< pick TOP_K)
                          '(begin (sys__node_array__set (nth PICKS_OF card) pick (nth picks pick))
                                  (set! pick (+ pick 1))))
                   (set! card (+ card 1))))))

;; ── card 0: the others started, its visit — the group's — then the CPU beside the cards, and the reduce ──────────────
(defun (experts layer_number)
  (let ((card 1))
    (sys__node_array__set HERE 0 layer_number)
    (share_picks)
    (while '(< card CARDS) '(begin (sys__node_array__set TP_ASKED card (sys__scheduler__add card tp_names tp_experts))
                                   (set! card (+ card 1))))
    (if (< 0 (ai_baidu__ernie_5_5__experts handed_input picks (nth EXPERTS_TIER layer_number) routed_tier nn__expert_tier 1))
        (let ((expert_sum (sys__scheduler__add CPU names experts_closure_form)))
          (ai_baidu__ernie_5_5__experts handed_input picks (nth EXPERTS_TIER layer_number) routed_tier nn__expert_tier)
          (nn__buffer__copy (sys__answer__wait expert_sum) routed LATENT_BYTES)
          (nn__vector__add routed routed_tier routed_tier))
        (ai_baidu__ernie_5_5__experts handed_input picks (nth EXPERTS_TIER layer_number) routed_tier nn__expert_tier))
    (nn__vector__partials_reduce GROUP routed_tier routed LATENT)
    (set! card 1)
    (while '(< card CARDS) '(begin (sys__answer__wait (nth TP_ASKED card)) (set! card (+ card 1))))))

(closure_starter_bindings tp_names)
