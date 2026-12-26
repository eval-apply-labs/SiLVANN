# Working on SiLVANN

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/developers_dark.svg">
  <img src="images/developers_light.svg" alt="A door and its fallback: nn declares the door nn__vector__matrix_multiply_vector_int8_tq_tqfp16_fp16 in
  its door list, and a silicon family's library puts its override into nn's table. The override's fit test takes the bit
  depths, widths and alignment its kernel covers (4 bits, whole blocks of 32 columns, rows 8-byte aligned, an x the
  lanes can hold): where the call fits, the family's own kernel runs; where it does not, nn's generic door takes the
  call silently, correct and sometimes far slower; on the OpenCL 2.0 families a kernel the card's compiler did not build
  is answered by nn's host body. The symptom: a profile showing nn_base__* for a door the family overrides
  means a fit test failed. Below, every silicon family the build makes and what answers the door in it: its own code
  where the call fits (x86_avx2, arm_neon, arm_gb10, amd_rocm6_wave64, amd_rocm10, nvidia_cuda12), or nn's generic door
  (nvidia_opencl1, intel_opencl1_igpu, khronos_opencl2, intel_opencl2).">
</picture>

## The shape of it

```
engine/src/engine/                the Eval-Apply Generalized Interpreter's evaluator
engine/src/packages/sys/          the language: lists, symbols, bindings, if, while, defun, compute and result
engine/src/packages/nn/           the Neural Network library: buffers, the expert collections, the arithmetic
engine/src/packages/ai_qwen_3/    the Qwen 3.5 family's layers as verbs
engine/src/packages/ai_z__glm_5_3/   GLM 5.3 Flash's layers as verbs
engine/src/packages/ai_qwen_image/  Qwen-Image 2.1's transformer and picture decoder as verbs
engine/src/packages/ai_deepseek_4/  DeepSeek-V4.1-Flash's layers as verbs
engine/src/silicon_families/      one folder a kind of silicon: what it answers for the packages
runtime/silvann_runtime/          Python: a model folder booted onto the machine, its tables and programs
```

A **model is a program**, written by hand in Lisp (`lisp/<family>.lisp`): one loop runs every layer, and a layer names
the model package's verbs, or nn's, over tables of its weights that the runtime makes. GLM's unfused layer
(`fused=False` in `glm5.py`) is the one the runtime writes itself, a few procedures a layer. The evaluator runs the
program on the host, and each verb launches its arithmetic on the silicon that holds the data — a card, or the CPU's
cores. The machine is a set of **workers**, one a device: the card is worker 0, a CPU socket a worker of the
`x86_avx2` family, and a program hands work to another worker with `sys__scheduler__add` and reads it with
`sys__answer__wait`: the work waits on that worker's queue, which several workers can hand work to at once, and its
value goes into the answer `sys__scheduler__add` handed back, which the program keeps and reads — never the worker
(▶ `sys`'s README). A computation can also move itself:
`(sys__scheduler__continue_on cu)` sends it — its bindings and the rest of its program — to worker `cu`, where it goes on
from its next form; onto its own worker it goes to the back of the queue. And a machine preempts: a
computation that has run 50 ms since it began, or since it went on, gives its worker up to what waits there, at the end
of a verb — the runtime boots every machine with `sys__scheduler__slice_us:50000` in `boot_commands` (`Machine.boot`'s
`slice_us`; `sys__scheduler__slice_cycles:<n>` counts the processor's clock instead, and a machine booted with neither
preempts nothing). Preemptive but not protected — a verb runs to its end — and a model's steps on one worker share that
worker's buffers between verbs, so a step that does runs inside `(sys__scheduler__compute_inline 'form)`, which no
slice gives up and a kill still ends. A verb never waits on another computation: it returns, and the program does the
waiting — `sys__answer__ready` in a `while`, or a step continued on the answer.
Every request carries the process it is of, inherited by what it asks: `(sys__scheduler__pid)` says which, and
`(sys__scheduler__kill pid)` takes its queued work off every worker's queue, their answers an error (`SCKL`), and ends
its steps still running at their next move, or slice; what it did is not undone. `(sys__scheduler__stop pid)` is the milder level: the process
is asked to end at the token it is on, which its program reads once a token with `(sys__scheduler__stopped)` — `generate`
does. The host has the same two (`Machine.new_process`, `as_process`, `kill`, `stop`): each conversation's turn is a
process, the server's `/cartridges/<id>/stop` asks it to stop, and `/cartridges/<id>/kill` kills it, its answer so far
kept and its conversation read again from its tokens at its next message.

Every package has a README; [Reading it](#reading-it) says in what order.

## Reading it

SiLVANN is about 125,000 lines, its docs included, and no one needs all of it: one model's way through it, end to end,
is about 58,000. The rest is the other models, the app around the chat, and each silicon's own kernels. A route, each
step what makes the next readable (the lines are 1.0.3's, comments included):

1. **The docs**, an afternoon: the [README](../README.md), [`concepts.md`](concepts.md), [`local_ai.md`](local_ai.md),
   [`users.md`](users.md) as far as an install, this file, [`models.md`](models.md) and
   [`compression.md`](compression.md). [`config.md`](config.md), [`tools.md`](tools.md), [`ui.md`](ui.md),
   [`platforms.md`](platforms.md) and [`results.md`](results.md) are for looking things up.
2. **A model as a program**: `lisp/qwen3_5.lisp`, with `lisp/generate.lisp` and `lisp/sampling.lisp` (400 lines), then
   the verbs they name — `engine/src/packages/ai_qwen_3/`'s README and `contracts/`, and `nn`'s `contracts/` (3,000
   lines, more than half of them comments).
3. **The evaluator and the language**: `engine/src/README.md`, `engine/src/engine/` with `operating_systems/` (4,800),
   then `sys`'s README, its `contracts/` and its code (20,000) — the lists, the bindings, the heap, the scheduler.
4. **The Neural Network library**: `nn`'s README and its code (15,000) — the buffers, the tables, the routed experts, and
   in `gpu/kernels/kernels.cuh` the arithmetic without the language — every door's generic body, what a family's own
   kernel stands in for.
5. **The model's verbs**: the rest of `engine/src/packages/ai_qwen_3/` (2,500).
6. **The runtime, for that model** (10,000): `runtime/silvann_runtime/machine.py` (the engine booted, its workers),
   `model_folder.py` and `fetch.py` (a pack on the disk and from Hugging Face), `qwen3_5.py` (the tables the program
   reads and the names it is written against), `generate.py`, `sampling.py`, `chat.py`, `session.py`, the expert tier
   (`expert_tier.py`, `experts_split.py`, `experts_file.py`, `ram_table.py`), `autotune.py`, and
   `start_silvann_server.py`, the server around them.
7. **Your silicon**: [`add_a_family.md`](../engine/src/silicon_families/add_a_family.md), the choice at the top of
   `engine/src/silicon_families/` (`choose.cuh`, `roster.cuh`, `card.cuh`, `entry.cuh`) and `host/`, then your
   architecture's family — its own files and its `overrides/`, a file for each group of nn's verbs (2,500-7,000 lines).

Leave until you need them: the other models, each a package, a runtime file and a program (600-6,000 lines each); the
other families' overrides (19,000 lines across them), each an architecture's own, worth reading for ideas when writing
yours; the app around the chat (`silvann_ui.py` and its modules in `silvann_ui_parts/`, `tools.py`, `browser.py`,
`users.py`, `sso.py`, `jail.py`); the pictures (`vision*.py`, `qwen_image*.py`); a ring of machines (`pipeline.py`);
and `engine/scripts/third_party/`, carried code.

## Where the programs are

A model's program is Lisp, written by hand, and it travels with the model: a model folder carries it in `lisp/`, and
its pack on Hugging Face with it — a program for each release that changed it, `lisp/v<X.Y.Z>/`, of which a boot reads
the highest release at or below its own and of its own major (`silvann_runtime/version.py`'s `RELEASE`: a 3.x engine
reads a `v3.*` folder alone); `lisp/dev/` before them all (a program of your own, or a development tree's:
`scripts/model_lisp.py FOLDER --link`); the files in `lisp/` itself are the programs of the releases before v0.24.0,
major 0's. A folder with no program of the engine's major gets its pack's at the boot, and where the pack has none
either the boot refuses, saying so. A release that retires a word sends its program as a new folder, and the
older releases keep reading theirs. A program written for an older release is refused at the boot, before it runs,
when it names a retired word, reads a name its loader no longer binds or says a form the loader no longer reads — from
v3.0.0 sys's bindings' words (`sys__bindings__add` is `sys__closure_bindings__add`), the names the loader binds for
the experts' handed input (`hand` is `handed_input`, `HAND_BYTES` `HANDED_INPUT_BYTES`) and the loader's
`(picture …)` and `(view …)` (`(closure_form …)` and `(closure_starter_bindings …)`). The refusal names each one and
its new name, says how to download the model's latest program and that nothing in the folder was changed
(`model_folder.py`'s RETIRED_WORDS, RETIRED_NAMES and RETIRED_FORMS). A pack's `version.json` (`{"version", "release", "updated"}`) is raised by every
upload that changes its files — `scripts/model_lisp.py --upload` raises it with the program it sends,
`scripts/pack_version.py NAME` after any other change — and a folder that is there then says **update**. The boot reads the folder's files and hands every form to the evaluator, as a REPL
would; a procedure is then a binding like any other, which a program can call or define again. The files are one a
family — `qwen3_5.lisp`, `glm5.lisp`, `mistral3.lisp`, with `qwen3_5_cpu.lisp` and `glm5_cpu.lisp` for what a CPU worker
runs, `sampling.lisp` for the sampler every model shares, and `generate.lisp` for an answer made on the card a token
after another, which every family shares; `qwen3_5_pictures.lisp` for the Qwen models' pictures,
`qwen3_5_tp.lisp` for a dense Qwen model over several cards, and `qwen_image.lisp` and `qwen_image_vae.lisp` for the
picture model — written in the release's `lisp/`, and a model folder
holds its family's copy. A program names the words of the engine it was written for: one an engine
does not have is an error when the program reaches it, and a `defun` of that name in the program — the old word
written as the new one — answers it. A token's layers are a loop:

```lisp
(defun (layers pos)
  (let ((i 0))
    (while '(< i RUN) '(begin (layer i pos) (set! i (+ i 1))))
    (type x)))
```

and a layer reads its tables out of arrays indexed by its place, so one procedure serves every layer of its kind:

```lisp
(defun (layer i pos)                                   ; the 35B: the mixer, then the MoE as one word
  (begin (mixer i pos h1) (ai_qwen_3__moe h1 (nth MOE i) x) (type x)))
```

The settings that differ between boots — a pack that keeps its residual rotated, the attention cache in tiers, the
experts on the CPU, a card's tier of them — are names the boot binds true or false, and the file's `if`s choose the
procedures by them when it loads. `MEASURED` on the 35B: the loop costs nothing a run resolves against the layers
written out one by one (99.5-102.5 tok/s against 99.8-102.9), the host's work hidden behind the card's.

The family's runtime class (`qwen3_5.py` …) makes what the program reads — the collections, the load, the buffers,
the tables (a node array of a matrix's planes and the shape's integers; the cells each verb reads are named in its
package's `contracts/objects/`) — and binds the names the file is written against: `_bindings`. Three forms are the
machine's rather than the language's: `(worker N …)` defines its forms as worker N, `(closure_form name form)` freezes
a form — a closure form, which carries no environment — for `sys__scheduler__add` to queue on another worker,
`(closure_starter_bindings name)` snapshots the bindings that closure form starts from where it runs — and a top-level
`if` choosing between `defun`s is defined as it stands (▶ `Machine.load_source`). A program written for an engine
before v3.0.0 says `(picture name form)` and `(view name)`, and is refused at the boot (▶ `model_folder.py`'s RETIRED_FORMS).

**Memory is counted**: a value is taken apart when its last holder lets go of it. A program can put that off with
`(sys__garbage_collection__manual #t)`, and what dies meanwhile waits until `(sys__garbage_collection__collect)`,
`(sys__garbage_collection__manual #f)` or the evaluation's end, so the program chooses where the teardown is paid;
what waits keeps its room until then. The mode stays on until the program turns it off, and the verb answers the
mode it replaced: `(let ((was (sys__garbage_collection__manual #t))) … (sys__garbage_collection__manual was))`.

**A verb refuses; the evaluator panics.** A verb that cannot do what it was asked leaves an error value, and the
program goes on — and so does a form whose head is not a verb (`((if c 'f 'g) x)`, a name nobody bound): an error
carrying `EVAV`, where the form stood; and a procedure given another number of arguments than it has parameters: an
error carrying `OPCA`, as a verb's is. A procedure chosen as a value is called with `funcall`: `(funcall (if c 'f 'g)
x)`. The evaluator itself stops in three places — a call it cannot make (`EVAV`, a procedure it cannot read), a form
it has no room to make (`EVNR`), a descent it has no room to remember (`EVAD`) — and each
abandons the evaluation where it stands, so the machine stops with it: every door refuses (`e.panic()` names the word) until a
shutdown and a boot. The runtime's `Machine` shuts down at once and raises `Panic`, the word first; the server answers
the turn with it, writes `⛔ stopped: EVNR — …` as its last line and ends, and nothing boots it again — starting it
again is yours (the UI's start).

**A token** is one program the runtime writes a step — `(begin (position TOKEN POS) (head))` — the token's embedding read
by the card from a table in RAM, the layers, the head. **An answer** is `(generate TOKEN POS N …)` on the card, the next
token each step's input, greedy or drawn by the sampler, until an end token; the session asks for eight a call.
**The sampler** is `head_sample`: the repetition penalty, the temperature, the top k, the top-p cut and a draw seeded
by the conversation's position, all on the card (`nn__vector__penalize`, `nn__vector__top_k`, `nn__result__draw`).

`models/<name>/programs.lisp` holds what a boot defined, with the key of what it was defined from — the pack, the
settings, the runtime's code and the folder's `lisp/` — for the boots that follow to read rather than define again.

**The card's tier of experts** is the `nn` package's: its expert records keep each expert's last two calls, and
`nn__expert__qualifies` moves one to the card when the older of them is newer than the older of the one it would
replace (and freely while the layer has room). The tier is a binding, `nn__expert_tier`: an entry for every worker, each
the tier its card holds (the card slot's layout, and where the CPUs keep every expert's parts, a layer at a time) or 0. A
program hands it to the verbs that use it and each reads its own worker's entry, so two cards hold two tiers under one
name. nn does the rest — `nn__expert_tier__visit` runs a token's picks through it, the `nn__expert_tier__note` word a
prompt chunk's, and `nn__expert_tier__stitch` puts an expert's parts back together in a card slot.

**The routed experts are run by nn** — `nn__routed__position` for a token's picks, `nn__routed__rows` for a prompt
chunk's (`engine/src/packages/nn/cpu/routed__*.cuh`): the picks in memory computed while the rest are read, the grouped
gate-and-up, the activation, the rotation, the weighted down, the sums in pick order. A model package's experts verb
reads its table into an `nn__routed` and keeps what is its own: the router, the hand's layout, the activation (Qwen's
SwiGLU, GLM's clamped one), a mask.

**A dense MLP is nn's word** — `nn__vector__mlp` for a position, `nn__matrix__mlp` for a prompt chunk
(`engine/src/packages/nn/cpu/opcodes/mlp__abi.cuh`, its table's cells in `contracts/objects/mlp.cuh`): the RMS norm, the
gate and up in one grouped launch, the SwiGLU, the rotation, the down with the residual added in the same launch. It is
the MLP site of Qwen's dense models and of Ministral.

**So is a plain grouped-query attention over a prompt chunk** — `nn__matrix__attention_layer` (`cpu/opcodes/attention__abi.cuh`,
its table's cells in `contracts/objects/attention.cuh`): the RMS norm, the queries and keys in one grouped launch and the
values straight into their cache rows, RoPE from tables of angles a position a row, the causal attention as many rows at
a time as the scores' buffer holds, the out projection with the residual added. It is the many-row form of the
one-position words Ministral's program takes, so Ministral reads a prompt as rows; a model whose attention normalizes its
queries and keys or gates its answer has its own package's verb (Qwen's).

**The experts' sums do not depend on which expert was ready first.** A verb computes the experts that are in memory while
the rest arrive, but each pick's output is kept apart and the picks are added in their own order — a token's downs in
one launch, a prompt chunk's in a slot each, added by `nn__expert__rows_reduce` — so the same prompt gives the same answer
bit for bit, whatever the system had paged in — except with a card's tier of experts, whose share of a token's picks
follows its promotions' timing: the card's sum and the CPUs' then split differently run to run, and round
differently. Over a prompt, an expert fewer positions pick than `nn__expert_major__vram_promotion_threshold_picks`
stays on the CPU: a variable bound at boot (`runtime/silvann_runtime/expert_tier.py`) by timing an expert's copy to the
card against the CPU computing one, the medians of five readings — 15 for GLM and 4 for the 35B on the test machine — and read by the prompt's
program.

## The interpreter at a prompt

`silvann_base_repl` (`silvann_base_repl.py`) boots the Eval-Apply Generalized Interpreter with no model — the processors'
own family, one worker, the language alone — and runs forms in one environment, a `defun` or a name defined with
`(define n 5)` there for the next form, until the input ends:

```
silvann_base_repl                      a prompt; from a pipe, a line for each form it is sent, the machine kept between
silvann_base_repl prog.lisp [-i]       each file's forms in order, its last answer written; -i, a prompt after
silvann_base_repl -e '(+ 1 2)'         each form's answer, a line each
```

So another program runs it as it would `java`: it writes forms, reads an answer a line, and closes the pipe when it is
done. An answer is a value as the reader reads it again (`3`, `2.5`, `#t`, `(1 a (2 b))`), an object by its kind
(`#<nn__buffer @753>`), an error (`#<error BNDU>`, the machine and its names kept), `#<refused …>` (nothing ran), or
`#<panic EVNR>` — the machine stopped, every form refused until `,reboot`. SIGINT (Ctrl-C) kills the form running and
nothing else: it answers `#<error SCKL>`. The commands are `,help`, `,quit`, `,reboot` (`card-budget-margin-mb=N` another
card budget margin for the new machine), `,load FILE`,
`,verbs [TEXT]` and `,tools FORM`, which runs the form by the model's tool (below); `--silicon` names another family. nn's buffers come from pools carved once at the boot, so it boots
none unless asked — `nn__buffer__getnew` answers `#<error NBNP>` — and `--nn` boots small ones (1 MiB at most a buffer),
`--params FILE` the device parameters a file names. The exit code is the last answer's: 0 a value, 1 an error, 2
refused, 3 a panic.

### One syntax, two Lisps

The engine's Lisp and the model's tool (`silvann_tools_repl`, [`tools.md`](tools.md)) are two evaluators that read one
core the same way (`test/src_one_syntax.py` holds it):

```
quote 'x   if   begin   let   set!   define   defun   while   and   or   ;comments
numbers  #t  #f  nil    + - * < > = eq?
```

`define` binds in the frame it runs in, the session at the prompt and a `let`'s or a procedure's inside one; `set!`
changes the nearest binding and refuses a name nobody bound (`#<error BNDS>`). A `while` written with its parts quoted,
`(while '(< i n) '(…))`, as programs before 1.1.0 were, still runs. Where the two part — the engine's scoping is dynamic
and the tool's lexical, the engine's tests take only truths and its arithmetic one kind of number at a time, a failed
call stops the engine's machine, text and `lambda` are the tool's — and why there are two at all:
[`two_evaluators.md`](two_evaluators.md). The tool hands a form to the
engine with `(engine '(form))`, and `,tools FORM` at `silvann_base_repl`'s prompt runs one by the tool.

## Adding a model

1. **Pack it.** The weights become a TurboQuant bundle: every matrix a record, rotated along its input and
   quantised to 4 or 8 bits, with a per-row scale. The packer is not published
   ([`local_ai.md`](local_ai.md#how-silvann-positions-itself)) — the runtime carries only the decoder it needs
   (`runtime/nn_unpack_model.py`, `nn_compressor.py`) — so a new model means a packer of your own, written to the
   published bundles' format (`runtime/nn_load_bundle.py`) and kept for yourself.
2. **Write its package** (`engine/src/packages/ai_<name>/`) if its layers are not ones nn or an existing package has:
   the tables' cells in `contracts/objects/`, the verbs in `cpu/opcodes/`, each a site of a layer written
   against `nn`'s doors. `engine/scripts/src_enroll.py` enrols a new package and `engine/scripts/src_assemble.sh`
   regenerates the manifests.
3. **Write its program and its runtime class**: the program in `lisp/<name>.lisp`, copied into the model folder's
   `lisp/dev/`, and the class (`runtime/silvann_runtime/<name>.py`) with the collections and the boot's section, the load,
   the buffers, the tables, the names the program reads, `step` and `prefill`. `mistral3` is the smallest to copy from
   (nn's words only), `qwen3_5` the fullest; `silvann_runtime/__init__.py` maps an architecture name to its class.

## Adding a silicon

`engine/src/silicon_families/add_a_family.md`. A family answers a small contract: memory and copies, a launch, and a
handful of arithmetic primitives (the lanes' sums, a half to a float, the tile it likes its GEMM in). The library's
kernels are written once against those answers; a family may also override a door with its own code, as
the AMD families (`amd_rocm6_wave64` for the MI50 on ROCm 6, `amd_rocm10` with ROCm 7 and later for the MI50, the
MI100 on and the Radeons of RDNA4, in wave64, one source), `nvidia_cuda12`, the OpenCL families, the Arm families (`arm_neon`
and `arm_gb10`) and `x86_avx2` do for the hottest ones — `amd_rocm10` the prompt's GEMM
tiles on the matrix cores (`v_mfma`), `nvidia_cuda12`
the GEMMs, the gemvs and the attention's scores on the tensor cores (`mma.sync`), and `x86_avx2` its matrix products
with AVX-512 where the processor has it, and its int8 products with VNNI where it has that too, chosen when the
library loads (`SILVANN_CPU_AVX512=0` keeps AVX2, `SILVANN_CPU_VNNI=0` AVX-512's int8); and `x86_base`, a processor
without AVX2, its experts' products — in integers through SSSE3, which it runs by default as `x86_avx2` does
(`experts_int8`), and in floats
through AVX without FMA where the processor has AVX and F16C, the Xeon E5 v2's (`SILVANN_CPU_AVX=0` keeps nn's there).
An override takes a call
only when its fit test passes — the widths, bit depths, alignment its kernels cover — and otherwise falls back to nn's
generic body silently: correct, sometimes far slower. When a profile shows `nn_base__*` for a door the
family overrides, find which fit failed. Where nn
gives a door a one-row and a many-row form that agree to the bit — the mix of an attention and its causal form, a
residual and its form over a prompt's rows, a norm and its rows — a family that answers one with its own arithmetic
answers the other with the same.
A prompt read as rows and the same prompt read a position at a time may sum in their own orders (the grouped scores add
in pairs, a card's GEMM in its own, a CPU's routed experts over a prompt go through the int8 GEMM), so they are checked as
a model is against Hugging Face: after the prompt the two must be nearer each other than the model is to Hugging Face, over
Hugging Face's five best tokens, and the tokens that follow may part only where the two best were within a quarter of a
logit of each other. What holds to the bit is one configuration against itself: the same model, options and input give the
same logits in every run (`test/src_runtime_repeat.py`). With a card's tier of experts the requests since boot are part of
the configuration: the tier warms as it is used, and an expert computed on the card rounds otherwise than on the CPU, so
the same requests in the same order from boot give the same logits, and one request alone after others may not.
The OpenCL families are two sources, each built as two families, as the AMD ones are: `khronos_opencl2_base` as
`khronos_opencl2` (any GPU whose OpenCL is 2.0) and `intel_opencl2` (Intel's from Gen9), and `khronos_opencl1_base` as
`nvidia_opencl1` (an NVIDIA card CUDA does not take) and `intel_opencl1_igpu` (Intel's integrated GPUs before Gen9).
`khronos_opencl2` runs on the MI50 through ROCm's OpenCL (nn's verbs, the 27B and the 35B against HF); `nvidia_cuda12` on
an RTX 5060 Ti (nn's verbs, every pack but GLM's against HF); `nvidia_opencl1` on the same card through NVIDIA's OpenCL
(nn's verbs, the 27B against HF) and on a GTX 1080 Ti (nn's verbs, the 35B against HF): the 1.2 build writes nn's kernels
as OpenCL C 1.2 with every pointer's address space worked out (`engine/scripts/opencl1_kernel_source.py`), and
`khronos_opencl1_base`'s README says what each 1.2 family is for and how a device is added. `intel_opencl2` and
`intel_opencl1_igpu` have not run on a card. The OpenCL families are built by every Linux install, with nothing installed for them: the headers are
Khronos' own, carried in `engine/scripts/third_party/OpenCL-Headers`, and they link against a stub of the OpenCL loader
made from `cl.h` (`libOpenCL.so.1`, the name every loader carries), so the machine's own loader is the one that runs. They
take a card only when no other family does — an NVIDIA card below compute capability 7.5 (a GTX 10x0), or a Turing card
without tensor cores (a GTX 16xx, whose CUDA kernels lose their tensor cores' speed), goes to `nvidia_opencl1`, an Intel GPU to `intel_opencl2` or `intel_opencl1_igpu`, an AMD card no AMD family lists, or
without ROCm's HIP, to
`khronos_opencl2` — and where there is no loader they do not load and the others run. One OpenCL family runs in a process.

## When a card faults

A kernel that reads a bad address does not come back with a stack trace. On AMD the runtime prints one line —
`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` — and aborts, and nothing after it runs. Find it with the platform's
GPU debugger, which stops the wave at the fault before the runtime aborts:

| | AMD | NVIDIA |
|---|---|---|
| debugger | `rocgdb` (stock `gdb` cannot) | `cuda-gdb` |
| memory checker | none ships with ROCm 6 | `compute-sanitizer` — reach for it first |
| exact instruction | `set amdgpu precise-memory on` | `set cuda memcheck on` |

The precise-memory switches are off by default because they serialise every memory access; without them the
reported instruction may sit a few past the faulting one — enough to name the kernel and the region, and the
surrounding instructions usually pin the line. When you think an address belongs to a known structure, check a
field of it you can predict independently before believing it.

## Checking a change

The engine's own suites and the model checks live in the development repository, not in this release. What
every change was held to there: the engine's self-tests, the claim and C-subset gates, and for a model, its
answer against Hugging Face's reference implementation and its prompt read as rows against a position at a time.
