;; THE SAMPLER ON THE CARD — the next token drawn where the logits are; only the token comes back. ▶ sampling.py
;;
;; Every model's program defines `(logits)`, which leaves the head's logits in `logits_h`, an fp16 vector of the
;; vocabulary. The draw is the host sampler's arithmetic: the repetition penalty over the recent tokens in `seen` — a
;; ring of the last SEEN, a place not yet filled −1, which the penalty skips — where `reads` says the penalty is on, the
;; temperature, the `k` largest and their softmax, the top-p cut, one draw. The random number is `seed` and `pos`
;; hashed, so a seed replays a conversation on any card.

(defun (head_sample reads penalty inv_t k top_p seed pos)
  (begin (logits)
         (if reads (nn__vector__penalize logits_h seen penalty) 0)
         (nn__vector__scale logits_h inv_t logits_h)
         (nn__vector__top_k logits_h k sample_picks sample_weights)
         (nn__result__draw sample_weights k top_p seed pos res)
         (nth sample_picks (nn__result__read res))))
