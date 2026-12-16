# ai_baidu__ernie_5_5 — ERNIE 5.5's own verbs

ERNIE 5.5 Flash Preview (Baidu; `ernie5_5_moe`) runs as `lisp/ernie5.lisp`, a program over this package's verbs and
nn's words. A layer's application is two verbs around its routed experts:

- `ai_baidu__ernie_5_5__before_experts` — the attention site (compressed attention, or sparse attention every seventh
  layer) and the experts' site up to the router: the handed input and the picks.
- `ai_baidu__ernie_5_5__experts` — the routed experts where they live, nn's routine over the model's table.
- `ai_baidu__ernie_5_5__after_experts` — the experts' sum back to the model's width, the shared expert, the streams.
- `ai_baidu__ernie_5_5__dense_layer` — a layer with a dense MLP in the experts' place (the first).
- `ai_baidu__ernie_5_5__head` — the four streams into the logits.

The tables the verbs read are in `contracts/objects/layer.cuh` and `contracts/objects/experts.cuh`.
