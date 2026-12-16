;; ERNIE 5.5 ON THE CPU — what the card hands the CPU worker: the routed experts, a layer at a time (▶ ernie5.lisp
;; `experts`): the handed input copied across — the experts' input in the latent, rotated, then the ten weights — and the layer
;; HERE names run over it by the model's own experts verb (ai_baidu__ernie_5_5's: nn's routed experts, the activation
;; soft-capped by the table's two caps) with that layer's experts table, the CPU worker's own. Each closure form ends with
;; the buffer it summed into, so that buffer is its answer: the card, waiting on the answer, is left holding it.

(worker 1
  (closure_form experts_closure_form
                (begin (nn__buffer__copy handed_input cpu_handed_input HANDED_INPUT_BYTES)
                       (ai_baidu__ernie_5_5__experts cpu_handed_input picks (nth EXPERTS_CPU (nth HERE 0)) cpu_routed)
                       cpu_routed))
  ;; a chunk's experts (▶ ernie5.lisp `experts_rows`): HERE's second its rows, every row's handed input — its picks in it —
  ;; copied across and run by the model's rows verb over that layer's table, the rows' sums its answer
  (closure_form experts_rows_closure_form
                (let ((row_count (nth HERE 1)))
                  (nn__buffer__copy handed_inputs cpu_handed_inputs (* row_count HANDED_INPUT_ROW))
                  (ai_baidu__ernie_5_5__experts_rows cpu_handed_inputs row_count (nth EXPERTS_CPU (nth HERE 0)) cpu_routed_rows)
                  cpu_routed_rows)))

;; what a CPU block sees: the closure forms, the tables, the card's handed input and picks — the closure starter
;; bindings, the bindings as they stand
(closure_starter_bindings names)
