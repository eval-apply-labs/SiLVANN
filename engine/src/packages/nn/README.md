# `nn` — the Neural Network library

`nn` is what a model is built with: the arithmetic its layers are made of, the structures that keep its
weights, activations and KV cache within reach of a card, and the verbs a model program is written in.
It is the second half of SiLVANN. The first half is the Eval-Apply Generalized Interpreter — the language
(`sys`, next door) and the evaluator that walks a program (`engine/`). `nn` is written against `sys` and
never the other way about: it adds kinds, objects and verbs to the language through the same three lists
`sys` uses, and a program calls `nn__vector__add` exactly as it calls `add`.

The evaluator runs on the host CPU, a thread for each worker. An `nn` verb is a call on one of those
workers; when it has arithmetic to do on a card, it hands the work to the card through a **door**, and
the card runs a **body** — a plain loop over raw pointers that knows nothing of the language.

## The ideas, in the order you meet them

**Storage is fp16; arithmetic is fp32.** A buffer never knows its element type: it answers an address and
a byte count, and each verb casts for itself. Every element is two bytes (`NN__PRIMITIVES__ELEMENT_BYTES`);
every body loads to `float`, computes in `float`, and rounds once on the way out. The one exception is the
DeltaNet recurrent state, which is fp32 because its decay multiplies into the same array every token.
▶ `contracts/objects/primitives.cuh`.

**An overflow is reported, not thrown.** A value too large for a half is stored as `inf`, as IEEE says,
and the body writes `NN__PRIMITIVES__FAULT_OVERFLOW` ("NPOV") into the worker's fault word, which reaches
the machine's fault channel at the next apply boundary. The value does not become an error object: that
would cost a synchronisation on every verb call (`MEASURED` on gfx906: 1.654 µs to launch and keep going,
28.816 µs to launch, wait and read the word back). ▶ `contracts/objects/primitives.cuh`.

**Kinds and verbs are rows.** `nn`'s kinds, objects and verbs are the same X-macro rows as `sys`'s, tagged
with this package's id so no two packages collide. From Python, `e.kinds()` and `e.verbs()` list them
alongside the language's. Count them rather than trusting a number here (today 3 kinds and 84 verbs):

```bash
cd src/packages/nn
grep -c 'X(PKG' contracts/macros/language_contract__kinds.cuh
grep -c 'X(PKG' contracts/macros/language_contract__verbs.cuh
```

**The kinds.** All three are objects — reference-counted, with a row in
`contracts/macros/language_contract__objects.cuh` — and none of them keeps its bytes in the heap. The
64-byte reference lives in the heap; the bytes it names live in `nn`'s own span or in a page.

| | what it is | what its release does |
|---|---|---|
| `nn__buffer` | an activation: an address and a class, lent from the pool | files it back in its class's free list |
| `nn__kv_ref` | a place in the conversation's KV cache, and the format its bytes are in | nothing — the cartridge owns the bytes |
| `nn__weights` | weights resident in a slot, or a view into a buffer: an address and a length | gives back its hold on the buffer it views, if any; a slot's bytes are the page's |

None of them can be built with `create` or cloned: a program asks a verb for one, and the verb decides
which slot it gets.

**One span, carved once.** At boot the host sums the sizes the config names and `nn` takes one allocation,
carved by arithmetic into its tenants: the activation buffers (five classes, one per role — `resid`,
`main`, `attn_out`, `logits`, `partials`), the
expert L1 arena, and the conversation cartridge (the KV tiers `sink`, `tq4`, `tq6`, `fp32`, the text and
the DeltaNet state). A sixth buffer class, `result`, is carved from a separate span of pinned RAM the
card can write. A config naming no `nn` key takes no span, and the package stands up without one.
The package's own device-wide state sits in its rows of the system register, `nn__HATCH_ROW_LIST` in
`contracts/objects/package.cuh`.

## The verbs, by what they are for

```
standing up         nn__package__init
buffers             nn__buffer__getnew  nn__buffer__getnew_ram  nn__vector__view  nn__vector__zero
                    nn__buffer__copy — a buffer from another worker, through RAM: `(nn__buffer__copy from to bytes)`,
                      read where its bytes are, the memory the buffer records
                    nn__vector__convert_fp16_fp32 — halves into floats, each exactly (a residual kept as floats)
vector arithmetic   nn__vector__add  nn__vector__pointwise_multiply  nn__vector__scale  nn__vector__scale_by_element
                    nn__vector__exp  nn__vector__softplus  nn__result__dot_product
matrix arithmetic   nn__expert__multiply_fp16  nn__vector__matrix_transpose_multiply_vector  nn__matrix__transpose
                    nn__matrix__from_vectors — a list of vectors, wherever each lies, copied into a matrix's rows
norms               nn__vector__rmsnorm  nn__vector__l2_normalize
                    nn__vector__rmsnorm_fp32_fp16_fp16 — the norm of a vector of floats, into halves
activations         nn__vector__softmax  nn__vector__sigmoid  nn__swiglu__combine
                    nn__swiglu__clamped — the swiglu clamped at a limit (GLM 5.3's MoE)
a layer's MLP       nn__vector__mlp  nn__matrix__mlp — a dense SwiGLU MLP, its norm and its residual, over a plane table
attention           nn__vector__rope_angles  nn__vector__rope_apply  nn__vector__attention_decode
                    nn__vector__attention_residual  nn__vector__attention_merge  nn__vector__attention_finish
                    nn__vector__attention_residual_tq — a residual over TurboQuant rows of a cache in tiers
                    nn__vector__attention_absorb  nn__vector__attention_expand — latent attention: the query absorbed into the
                    cached latent, the answer expanded by each head's value rows
                    nn__matrix__attention_layer — a prompt chunk through a plain grouped-query attention, over a plane table
                    nn__vector__rope_interleaved — a head's part turned on adjacent pairs, and back (DeepSeek-V4's, GLM 5.3's)
                    nn__vector__attention_softmax_sink — the scores' softmax, its sum taking a sink a head (DeepSeek-V4's)
hyper-connection    nn__vector__attention_hyper_connection_pre  nn__vector__attention_hyper_connection_post — several residual
                    streams collapsed into a sublayer's input, and mixed again after it, the streams halves (GLM 5.3's)
                    nn__vector__attention_hyper_connection_pre_fp32  nn__vector__attention_hyper_connection_post_fp32 — the same
                    with the streams floats, past fp16's range
                    (DeepSeek-V4's: a sink token's pass 300,000)
                    nn__vector__attention_hyper_connection_collapse_fp32 — the streams collapsed by the weights an earlier site computed, into
                    floats (DeepSeek-V4's)
n-gram memory       nn__vector__engram_gate_fp32 — looked-up rows' value into each stream, gated by its key's match, the
                    streams floats (DeepSeek-V4's)
deltanet            nn__deltanet__rank_1_update  nn__vector__deltanet_readout  nn__deltanet__conv_step
                    nn__vector__deltanet_step — one step, every head in one launch
                    nn__vector__attention_kimi_delta_step — Kimi Delta Attention's step, GLM 5.3 Flash's linear attention
turboquant codec    nn__turboquant__gemv  nn__vector__matrix_multiply_vector_int8_tqN_tqfp16_fp16
matrix              nn__matrix__create_turboquant  nn__matrix__create_fp16  nn__vector__matrix_row
                    nn__matrix__convert — the conversion the two datatypes name, built by its name and called (a
                    defun of init.lisp): nn__matrix__convert_tq4_tqfp16  nn__matrix__convert_tqfp16_tq4 …
                    nn__vector__length  nn__matrix__dimensions — a vector's length, a matrix's (rows columns)
                    nn__vector__getnew_like  nn__matrix__getnew_like — scratch shaped like an operand
hadamard            nn__hadamard__rotate
                    nn__hadamard__blocks — the rotation a head at a time
experts, weights    nn__element_cache__layer_create  nn__element_cache__reserve  nn__element_cache__assign_address  nn__element_cache__revoke
                    nn__element_cache__pending  nn__element_cache__view
the expert loader   nn__expert__request  nn__expert__prefetch — a node array of experts asked for, for a pick or
                    for a prediction, the missing ones read by the loader threads
                    nn__expert__settle — a layer's reads waited for and admitted
                    nn__expert__misses — the loader's counts
a card's tier       nn__expert_tier__note — a prompt chunk's picks the tier takes, marked for the CPUs to skip
                    nn__expert_tier__duplex — whether a copy each way runs at once at full speed
                    nn__expert_tier__written — the CPUs done with a layer: an exclusive tier's writes to RAM go
                    nn__expert__lend  nn__expert__lent — slots lent to a collection from the attention caches'
                    rows a conversation has not reached, and how many are live
routing             nn__vector__top_k
                    nn__vector__top_k_biased — chosen by σ + bias, weighed by σ alone (GLM 5.3)
                    nn__vector__top_k_scored — the same, the score a choice: the logit, σ, or √softplus (DeepSeek-V4)
sampling            nn__vector__penalize  nn__result__draw — the repetition penalty in place, and one draw
                    from top_k's weights after the top-p cut
tensor parallel     nn__partials__join  nn__vector__partials_reduce — a group's partial sums added up a tree onto
                    rank 0, and the sum sent back down it
reading values      nn__result__argmax  nn__result__element_at  nn__vector__elements_at  nn__result__read
the cartridge       nn__kv__reference
```

A few things worth knowing before reading them:

- **An arithmetic verb takes its output as an operand and answers it**, so calls chain:
  `(nn__swiglu__combine gate up out)` answers `out`. Passing `nn__vector__add` the same vector as an
  input and as the output is how a residual accumulates in place.
- **A verb is named for what it answers.** ⚖ 2026-12-07 *"if the result is a vector i can call nn__vector__gemv_tq8_tq8
  ... when i read a method i can just see what it will return at a glance"*: its object is the type of the operand it
  answers — `vector` one position's values, all its heads; `matrix` many positions, a row each; `result` a number in a
  result buffer — so `(nn__vector__add (nn__vector__matrix_multiply_vector weights x hidden) bias hidden)` says what
  each call hands the next. One position or many is the object: `nn__vector__mlp` one position's, `nn__matrix__mlp`
  every row's. A verb that answers a plain value or a sys object — a count, a name, a list, a node array of picks — keeps
  the nn object it reads (`nn__vector__top_k`).
- **A matrix and a vector together: the matrix first.** ⚖ 2026-12-07 *"explain in the docs that vector to matrix
  operations are done with the matrix as the first operand then, and we rationalize it by saying it is more compact when
  reasoning about it on paper"*: `(nn__vector__matrix_multiply_vector weights in out)` is `W·x` as it is written on
  paper. A list of vectors becomes a matrix when `(nn__matrix__from_vectors '(first second third) out)` has copied each
  into its row of out — they may lie anywhere — and `(nn__matrix__matrix_multiply weights inputs out)` is then the
  weights times every row in one GEMM.
- **A typed part names every operand's datatype in their order, the out's last** —
  `nn__vector__matrix_multiply_vector_tq4_tqfp16_fp16` the weights', the input's and the out's,
  `nn__vector__convert_fp16_fp32` the vector's and the out's — and a word for how the arithmetic runs stands before it:
  `nn__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16`, the same product in integers.
- **A vector knows its length and its datatype** (`(nn__vector__getnew length nn__vector__datatype__fp16)`): a verb
  given vectors reads the count from them, and refuses lengths that differ or another datatype.
- **`nn__vector__l2_normalize` is a sum of squares, not a mean.** `nn__vector__rmsnorm` divides by `n`; this does
  not.
- **Two ways to scale.** `nn__vector__scale` takes a factor the program holds, as a `sys__value_float`;
  `nn__vector__scale_by_element` reads one out of a buffer something upstream computed.
- **A verb whose answer is a number writes it into a buffer.** `argmax`, `dot_product` and `at` store one
  stamped 64-bit word — kind, a ticket naming the call, and the value — into their `out` buffer and
  answer the buffer; `nn__result__read` turns it into a `sys__value_int` or `sys__value_float` when the
  program needs the number. Put `out` in a `nn__buffer__getnew_ram` buffer and the read watches the word
  land in pinned RAM instead of waiting on the card (`MEASURED` on gfx906: 4.7 µs against 27 µs for a
  launch and a copy back). ▶ `contracts/objects/result.cuh`.
- **The router's choice lands in nodes the program made.** `(nn__vector__top_k x n k picks weights)`
  writes the `k` largest indices into the value words of `picks`, a node array the program created, and
  their softmax — HF's renormalised router scores — into `weights` as halves; the program reads expert `j`
  with `(sys__node_array__get picks j)`. The boot registers the heap with the worker's card so the card
  writes the nodes itself; a family that cannot (OpenCL on the MI50) has the verb copy them in.
- **A weight is loaded once and read where it lies.** The host loads a matrix with
  `reserve` → `nn.write` → `assign` (`python/nn_load_bundle.py`); `nn__element_cache__view` then mints an
  `nn__weights` for a span of that slot, bounds-checked against the slot, and every arithmetic verb takes
  it as it takes a buffer. `nn__vector__view` mints the same kind as a view into a buffer, which is how
  a program cuts one wide projection into heads. ▶ `src/docs/design/weight_load.md` (`src/docs/` is in the
  development repository).
- **The codec's verbs are rows of their own.** `nn__turboquant__gemv` multiplies by a quantised matrix
  without expanding it; `nn__matrix__convert` expands a matrix to fp16 (a matrix records its rows, columns
  and datatype — TurboQuant's codes and scales, or fp16 — so a verb reads its shape there). `nn__hadamard__rotate` is the
  rotation the Gaussian family depends on, with the sign flip fused in so half a transform cannot be
  applied. ▶ `src/docs/design/quant_families.md`.
- **Two gemvs, and the program picks.** `nn__turboquant__gemv` is exact in fp32; `nn__vector__matrix_multiply_vector_int8_tqN_tqfp16_fp16`
  quantises `x` to int8 in blocks of 32 and multiplies against the levels in int8 (a generated table beside the
  fp16 one), ~0.5–0.7% of the rows' rms away from it. They are two verbs so a boot program writes its layer
  `defun` with the one it wants. The generic body defines the arithmetic; a family's faster body for a door
  goes in its `overrides/`.
- **DeltaNet at one token is one verb, every head in one launch.** `nn__vector__deltanet_step` reads and updates each
  head's fp32 state in place and writes its gated, normed readout — gated by silu(z), Qwen 3.5's, or with its `gate`
  argument 1 by σ(z), Flash-Next's (the `nn__matrix__delta_update_readout_rmsnorm_gate` door). The three verbs it was built from
  (`rank_1_update`, `readout`, `conv_step`) remain, and `conv_step` still runs before it. ▶ `cpu/deltanet__header.cuh`.
- **A chunk's router picks go straight into its hand rows.** `nn__matrix__top_k` is `top_k` over rows, each row's
  picks written as words and its weights as halves into a buffer of rows, so a CPU worker reads a chunk's hands in one
  copy (ai_qwen_3's `experts_rows`).
- **A position's n-gram rows are read in the program.** `nn__matrix__engram_lookup` hashes the n-grams ending at a token — the
  token and the ones before it in a buffer of the conversation's, each times its multiplier, xored, each length's value
  modulo each head's size and offset into one table — reads their FP8 rows from the table's file through the system's
  cache, several at once, and writes them dequantised as halves, the buffer of tokens moved on: Flash-Next's n-gram
  embedding and DeepSeek V4's engram, which the host read between tokens. ▶ `contracts/objects/ngram.cuh`.
- **A position's attention is one query.** `nn__vector__rope_angles` writes a position's cos and sin (fp32) on the
  card, once for every layer, and `nn__vector__rope_apply` rotates every head by them; `nn__vector__attention_decode` is one query's
  attention over positions `from` to `to` of a `[position][kv_head][head_dim]` cache, grouped-query — so a
  sentence is a range of the one cache and needs no pages of its own. Several ranges — a conversation
  with a sentence evicted from its middle — are one `nn__vector__attention_residual` each (per head the largest
  score, the sum of weights and the unnormalised weighted `v`), folded by `nn__vector__attention_merge` and
  turned into halves by `nn__vector__attention_finish`: the same softmax as one call over all of them. A prompt's
  rows through a plain grouped-query attention are one `nn__matrix__attention_layer`, the many-row form of these words.
  There is no cache-writer verb: a program points `v_proj`'s output, and RoPE's output for `k`, at the
  cache's row for the position. These shapes are proposals awaiting a ruling. ▶ `cpu/opcodes/attention__abi.cuh`.

## How a verb reaches a card

```
a program             (nn__vector__add x y out)
the evaluator         finds the verb's row and calls it on the worker that holds the form
the verb              checks arity, kinds and bounds (nn__primitives__room, nn__primitives__fits)
                      finds the calling worker's doors (cpu/doors.cuh) — none: refuses with "NPND"
the door              nn_base__vector__add_fp16_fp16_fp16: packs a pointer to each argument and calls
                      nn__silicon__launch on the family the worker's card belongs to
the card              runs the body, nn_base__vector__add_fp16_fp16_fp16_body, and returns; nothing waits for it
```

The verbs that touch a card's bytes are written in the evaluator's verb shape and reach it through
`SYS__ENGINE__ABI__BRIDGE`; the buffer pool, the expert index and the KV resolver work on the heap and
`nn`'s own tables and launch nothing.

**The doors are one list.** `nn__CONTRACT__DOORS` in `contracts/abi/gpu.cuh` has one row per door: its
name, its function and its parameters, type for type with its kernel's. From that list come the table a
family fills (`nn__dispatcher`), the program's calls through it, and — in `gpu/doors.cuh` — one `__global__`
kernel and one `extern "C"` door per row. A row is only ever appended; the table carries its size, and a
program never reads past the size it was built with.

**Each door has one `__RUNS` line** in `gpu/doors.cuh` saying what it runs and how wide:

```
the form     WIDE       every lane runs the body, which divides the work by lane and block itself
             PLAIN      the body runs on one lane of one block; every other lane returns at once
             AS_INT     one lane, and the body's answer is stored as the call's stamp | a 32-bit int
             AS_FLOAT   the same, with a float's 32 bits
the body     in gpu/kernels/kernels.cuh
the width    blocks, then lanes per block. The blocks may be an expression of the door's own
             arguments — one block per row for a matvec, ceil(n / 256) for a pointwise body
the names    the row's parameter names, in order
```

⛔ **No door starts more than `NN__SILICON__LANES_MAX` lanes a block — 256, the narrowest family's limit**
(OpenCL on the MI50). The compiler refuses a door that tries, and every kernel declares it with
`__launch_bounds__`, because a kernel that declares nothing is compiled for 1,024 lanes and gets a quarter
of the registers.

**The host compiles the same bodies.** The host family answers `nn`'s arithmetic from libm and is one lane
of one block, so every body compiles into the program as a plain function and runs as the serial loop it
is. That is what the on-device check measures a card against (`scripts/src_abi_verbs_on_device.sh`, in the
development repository). The host family carries no `nn` door table, so an `nn` verb on a worker with no card
refuses with `NN__PRIMITIVES__FAULT_NO_DEVICE`.

## What `nn` asks of a silicon family

A body calls each primitive by its door, `nn__silicon__<p>`. nn answers every one itself (`gpu/silicon.cuh`, its base:
one lane of one block, libm's arithmetic), and a family answers one where its silicon does it its own way —
`nn_<family>__silicon__<p>` in `silicon_families/<family>/nn.cuh` (`x86_avx2`'s is `primitives/nn.cuh`), named by
`#define NN__SILICON__<P>__ANSWER`. Launch has no base where the doors are kernels: a card family answers it.

```
nn__silicon__launch           start a kernel: blocks, lanes, a pointer to each argument and its width
nn__silicon__expf             the precise functions by default — the ones numpy and PyTorch use
nn__silicon__sqrtf
nn__silicon__logf
nn__silicon__cosf / sinf      RoPE's angles — always the precise ones: an angle can be 100,000 radians
nn__silicon__lane / lanes     which lane of its block a body is on, and how many lanes
nn__silicon__block / blocks   which block, of how many
nn__silicon__lanes_sum        every lane's part added (or the largest); every lane of the block must
nn__silicon__lanes_max        call it at the same point, because it waits for all of them
nn__silicon__lanes_sums       several parts added at once, each as lanes_sum adds it — a GEMM tile's sums
nn__silicon__half_to_float    a half as the float it is — exact on every family; only the cost differs
nn__silicon__dot2             two halves by two halves onto a float, c + a.lo·b.lo + a.hi·b.hi
nn__silicon__gemm_tile        the tile it likes its GEMM in, answered as constants
```

Only what differs between silicon crosses: a clamp or a multiply is written once in C. The float-to-half
direction stays `nn`'s own, because it rounds and it is where an overflow is noticed.

`NN__ARITHMETIC__FAST` in `contracts/defaults.cuh` turns `expf` and `logf` to the card's fast functions.
It is **0, exact, by default**, so an oracle compares against a reference somebody else computed; override
it with `SILVANN_NN_ARITHMETIC_FAST=1` in the environment of `scripts/build_silicon_families.sh`. A card's
`expf` is not libm's either way, so host-against-card comparisons of softmax or rmsnorm need a tolerance.

## Which bodies are wide

```
WIDE      vector_zero  vector_exp  vector_softplus  vector_scale  vector_add  vector_pointwise_mul
          sigmoid  swiglu_combine        item i on lane i of all the blocks, stepping by all of them
          vector_scale_at                the same, unless the output covers the factor: a program may scale
                                         a buffer by one of its own elements, so then one lane runs the
                                         loop, reading the factor first
          matrix_matvec_transposed       a lane owns whole output columns; no combine step
          expert_multiply_fp16           one block per row, lanes along the row, a lane sum per row
          rmsnorm  vector_l2norm  softmax  vector_dot_product  argmax
                                         one block over the vector, the combine step between passes;
                                         argmax keeps the first index of the largest
          rope                           item i is one pair of one head
          deltanet_rank_1_update         a lane per element of the state, which reads and writes that one
          deltanet_readout               a lane per output column, summing down the key axis
          deltanet_conv_step             a lane per channel, which owns its window
          hadamard_rotate                a lane per output, its row of the Hadamard matrix applied directly;
                                         rotating in place, one lane runs the butterfly
          turboquant_gemv                one block per row, lanes along it eight bytes at a time, the
                                         width's own loop, x held as halves; codes decoded in registers
          turboquant_decode              item i is one weight
          attention_scores  attention_mix
                                         one block per query head; two launches, so the weights one
                                         writes are there for the other to read
serial    vector_at                      a value form, one lane
          matrix_transpose
```

A serial door's width is `1u, 1u` on purpose: widening is a change to the body, made on its own and
checked against the host. ⭐ **Move it, then make it parallel — never both in one step.**

`MEASURED` on gfx906 (MI50), at a 7B's MLP shapes, weights' bytes over time:

```
nn__expert__multiply_fp16       18944 x 3584   237 µs   573 GB/s
                                3584 x 18944   217 µs   626 GB/s
nn__vector__matrix_transpose_multiply_vector
                                18944 x 3584   6.9 ms    20 GB/s   14 blocks, one per 256 columns
                                3584 x 18944   1.2 ms   112 GB/s
nn__vector__rmsnorm             3584            40 µs             serial it was 1.8 ms
nn__vector__softmax              152064         740 µs             serial it was 96 ms
nn__result__argmax              152064         295 µs             serial it was 20 ms
```

⭐ **And the whole of Qwen2.5-7B, fp16 on one MI50**, a position at a time through all 28 layers and each
position one program: **41 ms a position** after the first, every token Hugging Face's greedy token in
fp32 on the CPU, its top five logits within 0.1. ▶ `test/src_qwen25_7b_decode.py`.

The matvec got there with `x` held in registers, 960 blocks striding the rows (`NN__KERNELS__BLOCKS_MAX`,
swept to a plateau at 960–1920), eight halves a load, and `nn__silicon__half_to_float` — without that last
step the software conversion held it at 188 GB/s. OpenCL runs `multiply_fp16` at 615–628 GB/s, with one
context per card: a context over several cards puts a coarse-grained allocation in host RAM, and every
weight is then read at PCIe speed. ▶ `silicon_families/khronos_opencl2_base/sys.cuh`.
Re-derive from the commits: `git log --oneline -8 -- ':(top)src/packages/nn'`, then read the
messages.

## What is built and what is not

Built: the activation pool, the cartridge's addressing (the four tiers, the resolver behind
`nn__kv__reference`, the layer table read from the config key `nn__model__layer_types`), the expert index and the load
protocol, the byte doors, and the verbs above. Composed programs are checked against Hugging Face and
numpy by the oracles in `test/` — `src_weights_oracle.py`, `src_mlp_oracle.py`,
`src_deltanet_oracle.py`, `src_deltanet_layer_oracle.py`, `src_attention_program.py`,
`src_gaussian_oracle.py`, and the whole of Qwen2.5-7B by `src_qwen25_7b_decode.py`.

The settings `nn` boots with — its buffer classes, the expert collections, the layer table — are written
from a model's `config.json` by that model family's runtime (`device_params` in
`python/silvann_runtime/qwen3_5.py`, `glm5.py`, `mistral3.py` …).

Not built: **the cartridge's KV tiers in use**. A model's cache in tiers — the first and the newest
positions in fp16, older ones in `tq8` and then `tq4` — is its attention table's
(`ai_qwen_3__attention_tiered`), not the cartridge's, and the runtimes size the cartridge's tiers at one
token; evicting the cold tail is not built.

⚠ The workers' evaluators are real threads. A worker's free lists take no lock, on the premise that only
threads running as that worker reach them, and each worker writes its own expert index; whether any test drives
two threads into one free list at once is unchecked.

## Layout

```
language_contract.cuh    this package's three lists, gathered: kinds, verbs, objects
manifest__header.cuh     what the package DECLARES
manifest.cuh             what the package DEFINES
manifest__gpu.cuh        what a silicon family's binary takes of it: the requests, the doors, the bodies
                         — and nothing of the language (scripts/src_compute_stands_alone.sh holds it to that)

contracts/               definitions only — nothing in here runs
  macros/                the three lists — language_contract__{kinds,verbs,objects}.cuh
  objects/               one file per subject: constants, layouts and four-letter fault words
                         buffer · cartridge · expert · deltanet · hadamard · turboquant · swiglu ·
                         primitives · result · package · attention · mlp · partials · routed
  abi/
    cpu.cuh                the C interface: nn_abi_read, nn_abi_write — bytes in and out of a buffer
    gpu.cuh                what nn asks of every family, and the door list
  defaults.cuh           the dials, and what they are when nobody turns them

cpu/                     everything the host evaluator runs
  <object>__header.cuh   what you can use: the description, then the contract
  <object>__impl.cuh     how it works
  doors.cuh              finding the calling worker's door table
  opcodes/               the verbs that reach a card, a header and a body per subject
  abi_surface__impl.cuh  the C interface as data, for a host language to bind

gpu/
  doors.cuh              one kernel and one door per row of the door list, and each door's __RUNS line
  kernels/kernels.cuh    the bodies: loops over raw pointers, nothing of sys in them
```

## Using it from outside

Python binds the C interface as `e.nn`, beside `e.sys`. It moves bytes between the host and a buffer on
the worker's card; an address inside the heap is refused, because the heap is `sys`'s.

```python
e.nn.write(address, arr.tobytes())
np.frombuffer(e.nn.read(address, n * 2), dtype="<f2")
```

A buffer's address comes from its heap node: `e.sys.peek(e.sys.full_address(ref))[2][0]`.

## Conventions

`nn` follows `sys`'s — names as package, type and rest with a visibility marker after the type
(`zzpackage`, `zzprivate`), three kinds of comment, headers as description then contract, and
`AI TEMPORARY COMMENT` blocks at the top of a file. ⚖ 2026-12-07 its own names say their role:
`nn__<object>__<method>` a verb and its door; `nn_abi__<object>__<method>` the verb's C entry, the Lisp side — its
arguments read, the door called (the bridge makes the adapter the evaluator dispatches, ▶ `SYS__ENGINE__ABI__ENTRY`);
`nn_base__<object>__<method>` nn's own answer to the door, `…_body` its kernel body, and the definitions a family
reuses; `nn_<family>__<object>__<method>` a family's answer. ▶ `../sys/README.md`. One difference: this package's
prose is gated. `scripts/src_rot_scan.py` fails on any comment here that names a file or a symbol the tree
does not have, or tells the story of how the code got this way.

## Checks

From the development repository's root:

```
bash scripts/src_selftest.sh               the language and nn's structures, compiled for the host
bash scripts/src_abi_verbs_on_device.sh    every nn verb on a card against the same body on the host
bash scripts/src_compute_stands_alone.sh   the bodies compile and link with no sys in them
python3 scripts/src_rot_scan.py            nn's prose describes the tree it is in
python3 scripts/src_claim_gate.py          every claim this tree writes down holds
```

## Where to read next

The design notes are in the development repository's `src/docs/`:

- `src/docs/design/activation_buffer_pool.md` — the buffer pool
- `src/docs/design/nn_span_layout.md` — the span, and the config keys that size it
- `src/docs/design/expert_lru_node_array.md` and `weight_load.md` — the expert index and how weights get in
- `src/docs/design/pack_container.md` and `quant_families.md` — the packed bundle and the codec
- `src/silicon_families/add_a_family.md` — the seam from the family's side
