# A model's config

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/config_dark.svg">
  <img src="images/config_light.svg" alt="Where a model's parts live, and the setting in its config that moves each: the
  dense model on the card (card, num_cards), or in RAM with card cpu; the context's cache on the card, sized for
  max_context (kv tiered or fp16); the routed experts every one on the card (experts_from card), or on the CPU, copied into
  RAM or read from the disk (experts_from ram or disk, auto choosing by the memory there is), with a
  tier of the experts used most on the card (card_experts_gb), promoted from
  RAM as they are picked; the n-gram memory's tables (ngram_from for Qwen 3.8 Flash-Next, engram_in for DeepSeek)
  copied into RAM, read into the system's file cache, which gives the memory back to other programs as they need it, or
  read from the disk (ram, cache or disk); on Windows what a program puts on an NVIDIA card counts against the commit
  limit, the RAM and the page file together, though it takes none of the RAM.">
</picture>

A model's config is a JSON file in its folder's `configs/`. The server reads it when it starts:

- `models/<name>/configs/default.json` by default, written when the model is downloaded;
- or another file, named as the server's first argument:
  `python3 start_silvann_server.py --model models/<name> long.json` — a file in the model's `configs/`, or a path.

The UI's **Options** view edits these files. Its **new config** button starts a file with the server's keys at their
defaults (`image` aside), and its **config guide** button opens this page: a config holds settings only, and every key
and every option is explained here.

## How a config is written

- **A config is an override.** Every setting it leaves out is chosen for the machine at each boot — the context, the
  card, where the experts sit, the tier on the card and its sizes ([below](#what-the-config-leaves-out-is-chosen-for-the-machine)).
  The downloaded `default.json` leaves them all to the boot, and is the one to run: name a key or an option only to
  hold it where you want it, and a placement you name is kept as it is. How many cards the model runs on, `num_cards`,
  is `"auto"` in the downloaded config: every card the machine shows of the first one's size, where the model runs on
  several (below). Whether they serve one conversation or several at once is `multi_user`.
- **Leave a key out** to take its default. A config of `{}` is a valid config.
- **A key starting with `_` is ignored**, so a config written by an earlier release, with its notes (`_note`,
  `_options` …), still loads.
- **A config sets a machine's whole setup:**
  - the keys at the top are the server's;
  - `options` are handed to the model's runtime, and each family takes its own (below).
- **An option the model does not take stops the server** when it starts, with the option's name in the message.
  `kv`, `chunk`, `experts_from` and `picture_weights` refuse a value they do not list, the same way.

```json
{
  "max_context": "auto",
  "thinking": true,
  "sampler": "generation",
  "tools": "chill",
  "options": { "kv": "tiered" }
}
```

## The server's keys

| key | default | what it sets |
|---|---|---|
| `max_context` | `"auto"` | The longest conversation, in positions. Its cache is on the card from boot, sized for it. `"auto"` (or `"max"`) means as many as the card holds beside the model, up to the model's own length — 262,144 for the Qwen models and Ministral, 1,048,576 for GLM, DeepSeek-V4.1-Flash and Inkling 2 Mini — found when the server starts and kept for the conversations after. On a machine with no card of its own — the CPU alone, or an integrated GPU sharing the PC's RAM — there is no card to measure, and `"auto"` is 32,768 so that the cache does not take the RAM unasked; a number gives it more (the 2B's cache is about 12 KB a position, 3.2 GB at its whole 262,144). A number holds it there instead. A Qwen MoE model's, GLM's or Inkling 2's tier of experts holds experts in the part of that cache a conversation has not reached, and gives it back as the conversation grows ([below](#the-context-and-the-tier-share-the-card)). How many positions 100 MB of the card holds is [below](#how-many-positions-100-mb-of-the-card-holds). |
| `max_tokens_per_video` | `8192` | The most tokens a video attached to a message becomes. Its frames share them. Reading a video holds 57–74 KB of RAM a token, which the server counts when it chooses whether the experts fit in RAM. |
| `thinking` | `true` | Whether the model reasons before it answers, in a new conversation. A conversation's own switch (the UI's **thinking mode**, `silvann_cli --nothink`) turns it off for that conversation. |
| `system` | the model's own | The system prompt every conversation starts with. Left out, the model's own: Qwen's "You are a helpful AI assistant.", the `SYSTEM_PROMPT.txt` in Ministral's pack, none for GLM and DeepSeek. |
| `user_system_prompt` | `"no"` | `"yes"` lets whoever creates a conversation give it a system prompt of its own instead of `system`: the UI's **New conversation** box shows a field for it, and `silvann_cli --system` and the API's `"system"` set it. `"no"`: every conversation has the server's, and one a conversation is created with is not used — a subagent's config's `system` too ([`tools.md`](tools.md#subagents)). |
| `sampler` | `"generation"` | How the next token is chosen. `"generation"` uses the model's own `generation_config.json`. `null` takes the most likely token (greedy). A dict sets its own: `{"temperature", "top_k", "top_p", "repetition_penalty", "seed"}`; what it leaves out is temperature 1.0, top_k 20, top_p 0.95, no penalty, a new seed each time. A `seed` gives the same answer to the same conversation. |
| `tools` | `"chill"` | What the model's tool, a Lisp REPL on the server's machine, may do without asking in a new conversation. `"ask"`: read in the workspace and allowed folders. `"chill"`: read anywhere. `"full-auto"`: everything. `"no"`: no conversation has the tool. |
| `tools_folder` | `workspace/` | Where the REPL starts, and where it reads without asking. By default it is `workspace/` beside the conversations. |
| `tools_config` | `"default"` | The machine's tools file: which of the REPL's tools are on, and their settings — the picture model, a SearXNG's address, a search API's key ([`tools.md`](tools.md#the-tools-file)). A name is `tools/<name>.json` beside the conversations; a path ending in `.json` is that file. `"default"` is `tools/default.json`, which the server makes at its first start. |
| `lora` | `null` | A LoRA in the model's `loras/`, loaded at boot: the one a conversation runs under unless it names its own. An adapter is switched between conversations; a rank-1 mask stays for every conversation ([`tools.md`](tools.md#subagents)). |
| `vram_margin_mb` | `50` | How much of each card the setup chosen at boot leaves free, in MB, for whatever else draws on it (a desktop, a browser). `0` on a card nothing else uses. |
| `num_cards` | `"auto"` | How many of the machine's cards the model runs on. `"auto"`, or the key left out: every card the machine shows — those of the first card's size, from the first on (a group's cards each hold the same share), and the ones `HIP_VISIBLE_DEVICES` or `CUDA_VISIBLE_DEVICES` leave — where the model runs on several in the way `multi_user` asks, else one: Ministral runs on one, Inkling 2 Mini on two at the most, and Flash-Next on one with `multi_user` `"no"` unless the number is named. Where the boot then refuses the split — two cards with no path between them, a LoRA, heads the cards do not share evenly — the server runs the model on one card and says why. A config's `card` naming a card, or a ring's machine (`pipeline_parallelism`), is one card. `1`: one card. `2`, `4` …: with `multi_user` `"no"`, every layer split over the machine's first cards ([tensor parallelism](#tensor-parallelism), a developer preview) — for the Qwen models, GLM and Inkling 2 Mini their `tensor_parallel`, for DeepSeek its `cards`, for Flash-Next its `tensor_parallel` with every card the whole dense model and the routed experts shared out among the cards' tiers (a second card a second tier for the one conversation, not more context: every card holds the whole of it); a model that runs on one card refuses more. A config written before it may still say `"options": {"tensor_parallel": 2}`, which `"auto"` keeps; with a number the two must agree. |
| `multi_user` | `"no"` | What several cards are for. `"no"`: one conversation at a time, its model split over the `num_cards` cards. `"yes"`: several conversations at once, one on each card, every expert in RAM and each card's tier a copy of some of them. On a machine's one card, `"yes"` holds two conversations there for a Qwen MoE model (the 35B, the 122B, the 397B), for GLM 5.3 Flash and for DeepSeek-V4.1-Flash, the card on one's layers while the CPU computes the other's experts — every expert in RAM, on the CPU, and no tier of experts on the card: worth it as far as the card's part of a token takes as long as the CPU's (two at once 1.65-1.77× one's tokens a second for the 35B on an MI50, 1.31× for the 122B, whose token is mostly the CPU's, ~1.77× for GLM on a DL380, 1.53× for DeepSeek there, its experts on a CPU worker a socket). Over several cards `"yes"` holds a conversation on each card for a Qwen MoE model, for Qwen 3.8 Flash-Next, for GLM 5.3 Flash and for DeepSeek-V4.1-Flash — each card the whole dense model, the CPU the experts of every card's — and each card keeps a tier of its own for its one conversation (`card_experts_gb`, chosen at boot where the config names none), promoted by that conversation's picks alone and lent the rows of its own cache that conversation has not reached — DeepSeek's lent none. The tier is what makes a card each worth more than two on one card: after a 2,048-position prompt at the setup the boot chooses, the 35B on two MI50s 99.8 tokens/s together with a 10.25 GB tier on each against 62.9 with none (2.07× one conversation's), GLM on a DL380's two cards 27.3 against 23.2 (1.66×); DeepSeek 1.66× with none, a CPU worker a socket. `"no"` splits one conversation over them. A dense model (the 27B, the 4B, Ministral) holds one conversation, the conversations taking turns on the card as with `"no"`. With the experts read from the disk `"yes"` is refused: RAM would be a cache of them that each conversation keeps its own way. |
| `card` | `"auto"` | Which of the machine's cards to run on: `0`, `1` …, `"auto"` the first, or `"cpu"`, which uses no card (the CPU and its RAM). With `num_cards` above 1 leave it `"auto"`: the group is the first cards. |
| `options` | `{}` | Handed to the model's runtime, below. |
| `image` | the picture model's own | The settings of a picture the REPL draws, as a picture model's config has them (below). |
| `image_model`, `image_card` | — | Older keys for the tools file's `image` settings `model` and `card`, still read: one a config sets, other than `"auto"` and `null`, is used over the tools file's for this model. `image_model: "no"` turns pictures off for it. |
| `workers` | `[]` | Other SiLVANN servers, `"host:port"`, that a subagent of another model runs on ([`tools.md`](tools.md#subagents)), before the servers a registry lists ([`tools.md`](tools.md#servers-found-through-a-registry)). Each asks for a sign-in: this server's is the account its tools file's `agent` entry names. With none free, this machine lends its card. |
| `pipeline_parallelism` | `"no"` | `"yes"` runs the model over several machines in a ring, each with a run of its layers ([`users.md` §6](users.md#6-a-model-over-several-machines)). Each machine's `max_context` is the same number, or `"auto"` on every machine: each then holds what its card holds beside its layers, and the ring the least of them. |
| `pipeline_parallelism_layers` | — | This machine's run of the layers, first-last, as `"0-23"`. Needed with `pipeline_parallelism` `"yes"`. |
| `pipeline_parallelism_next` | — | The machine after this one, `host:port`. The last machine names the first. |
| `pipeline_parallelism_prev` | — | The machine before this one, a host or an address. The first machine names the last. This machine's link takes that machine alone: what comes over it is run. A ring's config without it works as it did — the link takes the first machine that connects, and the log says so. |
| `pipeline_parallelism_port` | `8766` | Where this machine listens for the one before it. |

### A picture from the text model

A text model's REPL has `(image "prompt")` ([`tools.md`](tools.md)). Which picture model draws, on which card, or on
which other server, is the tools file's `image` entry ([`tools.md`](tools.md#the-tools-file)). When the server finds no
picture model, or the entry switches it off, `(help)` lists it as a comment saying why, and it answers at once with an
error that says why, so the model tells the user.
The model calls it like any command, the user sees the picture's progress, and the picture appears in the
conversation.

**On the text model's card** (the entry's `card: null`), drawing a picture switches what is on the card:

1. The conversation on the card is read off into RAM.
2. The text model shuts down.
3. The picture model boots, draws, and ends.
4. The text model boots again as it did at the start.
5. The conversation goes on where the call stopped.

**What it costs** is the text model's boot on top of the picture. MEASURED on an MI50: the 27B and the 35B came back
in 16–17 s, and their answers went on to the same tokens as without the switch. While the picture is drawn, other
conversations wait: the server answers them 503 with `Retry-After`.

**On a card of its own** (`card: 1`), none of that happens, and that is better where the machine has a free
card. **On another machine** (`host: "http://host:port"`, a SiLVANN server running a picture model), none of it happens
either: the picture is drawn there and copied into the conversation. A picture server drawing another conversation's
picture is waited for, up to 10 minutes.

A picture model (Qwen-Image 2.1) reads `card` and `image`:

| key | default | what it sets |
|---|---|---|
| `image` | `{"width": 1024, "height": 1024, "steps": 40, "seed": null, "count": 1}` | A picture's settings. `width` and `height` are multiples of 32 from 256 to 2,048. More `steps` are finer and slower. `seed: null` takes a new seed each picture. `count` (1 to 8) is how many pictures a prompt makes, seeds `seed`, `seed + 1`, …: drawn at once, one on each card, where the machine has several cards, and one after another on one. A message may set its own: `--size 768x1024 --steps 20 --seed 7 --count 4`. |

## What the config leaves out is chosen for the machine

A model whose `options` do not name its whole placement — `experts_from` and `card_experts_gb` — has one
tried on the card when the server starts:

1. **The whole model on the card**, where the card holds it beside the whole context — the `max_context` asked, or
   with `"auto"` the model's own length. A dense model (the 27B, the 4B, the 2B, Ministral) is always on the card. A
   MoE model there computes every expert on the card, the fastest it runs.
2. **Otherwise the experts on the CPU, in RAM**, when they fit there with about 3 GB to spare (the server's own 2 GB,
   what reading a video holds, and 500 MB more; a container's memory limit counts). The card keeps a copy of the
   experts a conversation picks most, its tier, and computes those itself.
3. **Otherwise the experts read from the disk**, into a cache in RAM of what the process may hold, the card's tier fed
   from that cache. Here the card's tier and the RAM's cache hold different experts, so together they hold more of
   them: an expert the card takes is the next the cache lets go, and one the card gives up is read back from the disk
   at once — it was picked often enough to earn the card.
4. **With the experts on the CPU**, the card's tier gets the largest size that boots beside the context's cache, in
   steps of 256 MB.

So a model takes the first of these the machine holds. A MoE model that does not fit the card beside its whole context
runs from RAM rather than on the card with a shorter context — Inkling 2 Mini on a 16 GB card is on the card for
`"max_context": 2400` (53 tokens/s on an RTX 5060 Ti), and in RAM for `"auto"`, at 802,816 positions. From the disk the
RAM is what sets the pace: GLM 5.3 Flash on that card with a 4 GB tier answered 3.1 tokens/s with an 8 GB cache, 4.5
with 24 GB and 5.9 with 55 GB.

Every trial boot holds `vram_margin_mb` of each card beside it, so what is chosen leaves that much free for whatever else
draws on the card — a desktop, a browser. 50 MB by default; `0` on a card nothing else uses. Where the experts' RAM is
registered with the card (`experts_register`), the trial also holds what maps it there: 2 MB a GB registered.

**The cache comes first.** The whole context's cache is sized before the tier: a smaller tier costs a little speed, but
a cache too small refuses a conversation. Where the context `max_context` names does not fit beside the model, it gets as
many positions as the card holds, down to 4,096, and the tier only what is left once it is whole. With `max_context`
`"auto"` a MoE model's experts are on the card only where it holds them beside the model's whole length, and otherwise
on the CPU, and the context grows to the model's whole length as far as the card holds it. Where it is whole, the
tier gets what is left of the card. Where it is not, a tier lent the cache's unreached rows (below) keeps the least the
model takes, a slot a layer, and the context the rest: GLM on 16 GB of an MI50 gets 790,528 positions and a 0.5 GB tier
of its own, lent the rows a conversation has not reached. A tier lent nothing leaves the card to the context.

**Without a card of its own** — the CPU alone (`"card": "cpu"`), or an integrated GPU before Gen9 (`intel_opencl1_igpu`), whose
memory is the PC's RAM — nothing is tried: the model's own defaults, and `"auto"` is 32,768 positions. An integrated GPU
reads pictures on the CPU unless the config's `picture_pixels` gives them room.

### The context and the tier share the card

A Qwen model's cache, and GLM's, is sized at boot for the whole context, but a conversation only writes the positions it
has reached. With the experts on the CPU, the card's tier of experts also holds experts in the rest of the cache, the
rows no conversation has reached: on an RTX 5060 Ti 16 GB, the 35B-A3B at 262,144 positions lends its tier 2.4 GB of
them; on a 32 GB MI50, GLM 5.3 Flash at its 1,048,576 lends its tier 11 GB.
As a conversation grows, the tier gives those rows back 8,192 positions at a time, before the conversation writes there.
With the experts read from the disk, the experts the tier held in them are copied into the RAM's cache as the card lets
them go, so a later pick finds them there rather than on the disk: the 35B-A3B handed 19 to 36 experts down at each
8,192 positions, and every one still in RAM held the pack's bytes.
When a shorter conversation comes onto the card, or one starts afresh, the tier is lent them again. So `"auto"` needs no
tier size and no context to be set: a short conversation has nearly the whole card for its experts, and a long one
has its cache. `"lend_cache": false` in the options keeps the tier to its own memory.

**The choice is kept** in the model's folder as `autotune.json`:

- The server's log says what was chosen and why.
- The next start with the same config on the same machine takes it without trying, until SiLVANN is updated: an
  update chooses again, as it may change what a boot needs. Delete the file to choose again sooner.
- If 1 GB more of a card is free than when the choice was made (another program held it then), or the card refuses
  the kept setup, the choice is made again.

**What the config names is kept.** A placement named in full, or `"experts_from": "card"`, boots as it is, untried, at
a `max_context` the config gives as a number; with `"auto"` its context is still found by trying. Otherwise the rest
is chosen around what is named, and `"auto"` names nothing. A tier's size or `experts_int8` named alone puts a Qwen
model's experts on the CPU, the only place they apply. For example,
`{"experts_from": "ram"}` has the experts on the CPU, in RAM, and the tier chosen, `{"experts_from": "auto"}` all of it, and
`"card_experts": "no"` asks for no tier.

### How many positions 100 MB of the card holds

Past the first 4,352 positions, which are kept at 16 bits, every 100 MB of the card holds about this many more positions
of a conversation (measured from the cache each model sizes at two contexts):

| model | positions a 100 MB |
|---|---|
| Qwen 3.6 35B-A3B (`silvann_tq_D8E4_qwen3.6_35b_a3b`) | 10,000 |
| Qwen 3.8 27B (`silvann_tq_D4_qwen3.8_27b`) | 3,200 |
| GLM 5.3 Flash (`silvann_tq_D8E4_glm_5.3_flash`) | 8,800 |
| Ministral 3 14B (D4 and D8: every position in halves) | 625 |
| DeepSeek-V4.1-Flash (`silvann_tq_D8E4_deepseek_v4.1_flash_1017`: a window, then compressed latents) | 18,600 |

## The Qwen models' options

These options apply to Qwen 3.6 35B-A3B, Qwen 3.8 27B, and Qwen 3.5 122B-A10B and 397B-A17B.

| option | values | what it sets |
|---|---|---|
| `kv` | `"tiered"` by default, or `"fp16"` | The conversation's cache. `tiered` keeps the first 256 and the latest positions in halves, and the rest at 8 bits. |
| `tiers` | `[sink, hot, warm]` | The tiers' sizes; `warm` may be `"rest"`. The default is `[256, 4096, "rest"]`. `[256, 4096, N]` keeps the `N` positions before the latest 4,096 at 8 bits and the older ones at 4 bits, for small cards. |
| `chunk` | 1 to 1,024, default 512 | How many positions of a prompt go through a layer at once. |
| `mixers` | `"verbs"` by default, `"compositions"` or `"products"` | How a layer's attention and DeltaNet run: `verbs` the model package's C verbs; `compositions` written in the program over nn's verbs; `products` those compositions lowered once at boot into lists of products. The same logits, bit for bit. `compositions` and `products` run on one card; `products` also needs `kv` `"tiered"` and one seat. |
| `boot` | `"auto"` by default, `"program"` or `"python"` | What stands the model up: `program` its own Lisp program (`lisp/load_base.lisp`, `lisp/qwen3_5_load.lisp`), which reads the pack's `config.json` and its weights itself; `python` the Python loader, deprecated in 4.0.0 and removed over 4.1 and 4.2. `auto` is the program wherever it stands the setup up, and the loader elsewhere; `program` refuses such a setup and says why. In 4.0.0 the program stands up one card or the processor, one conversation at a time — a dense model, or one with its experts in RAM (`experts_from` `"ram"`) — without `mtp`, a LoRA, `stream`, `experts_sockets` 2 or the `products` mixers, and not through OpenCL 1.2; and it reads no pictures yet, so a pack with a vision tower boots through the program only with `picture_pixels` `0`. The same logits either way. The program opens files only inside the model's folder (and `experts_dir`), every symbolic link followed first: a folder whose `layers/` or `global.pkl` is a link to somewhere else is refused — link the whole folder, or use hard links. |
| `experts_from` | `"auto"`, `"card"`, `"ram"`, `"disk"` | Where the routed experts are. `card`: every one of them on the card, which computes every pick. `ram` and `disk`: on the CPU, the card a tier of them — `ram` copies them into RAM; on Windows each layer's experts are read ahead in long reads first, as Linux does on its own (`SILVANN_READ_AHEAD=1` or `0` asks for it or not anywhere); `disk` reads them from a file as they are needed and keeps the ones used in the engine's memory (`experts_ram_gb` sets how much). `auto`: chosen at boot — the card where it holds them beside the whole context, else RAM where they fit, else the disk ([above](#what-the-config-leaves-out-is-chosen-for-the-machine)). A config from before 1.8.0 may say `experts_on` instead, which is still read: `"card"` is `"card"` here, `"cpu"` the other three. |
| `experts_ram_gb` | gigabytes | With `experts_from: "disk"`, how much RAM keeps the experts used. By default, what the process may hold less a quarter of it (at least 3 GB, at most 4 GB) kept for everything else. |
| `experts_ahead` | `"auto"` by default, `"no"`, or a number | With `experts_from: "disk"`, how many of the next layer's experts are read before it asks for them: each layer's router also guesses the next layer's picks, and the experts it guesses best that are not in memory are read while the layer computes. `auto` reads as many as the disk starts in that time, one or two. The answer is the same either way. |
| `card_experts` | `"yes"` by default, or `"no"` | With the experts on the CPU, in RAM or read from the disk, whether the card keeps its own tier of them, sized at boot ([`users.md`](users.md#the-cards-tier-of-experts)). |
| `card_experts_gb` | gigabytes | The tier's size, rather than the size chosen at boot. Named alone, it puts the experts on the CPU. With `experts_from: "disk"` the tier is fed from the disk's cache in RAM, which then keeps none of the experts the card holds ([above](#what-the-config-leaves-out-is-chosen-for-the-machine)). |
| `lend_cache` | `true` by default, or `false` | With a tier, whether it also holds experts in the cache's rows a conversation has not reached, given back as it grows ([above](#the-context-and-the-tier-share-the-card)). |
| `experts_int8` | `true` by default on an x86 processor (with AVX2 or AVX-512, where no card's tier is beside the experts), `false` with AVX2 or AVX-512 beside a tier and on Arm, or either named | With the experts on the CPU, a generated token's experts are multiplied in integers: faster, and slightly less exact. Named alone, it puts the experts on the CPU; left out, an integrated GPU in the CPU's place (`igpu_cpu`) multiplies them exactly. |
| `experts_sockets` | `1` by default, or `2` | With the experts on the CPU from RAM, a CPU worker on each of two sockets, each holding half of every layer's experts in its own memory and computing a token's picks among them, the card adding the two sums; a prompt not streamed is then read a position at a time. One card of one seat, no MTP layer. ⚠ Slower than one worker for now — the 35B's token 23 % on two Xeon E5 v4: each socket renumbers a token's picks in the program. |
| `experts_lock` | `false` by default, or `true` | With the experts copied into RAM (`experts_from: "ram"`), lock them there, so the system never swaps them out to keep files cached (Linux's `mlock`). The boot refuses where the experts are more than the process may lock (`ulimit -l`): raise `memlock` for the user in `/etc/security/limits.conf` and log in again. The system setting `vm.swappiness` 1 makes the system unwilling to swap any process out, though it does not forbid it. |
| `experts_register` | `"auto"` by default, `true` or `false` | With a card's tier (`card_experts_gb`) fed from the experts in RAM, register that RAM with the card, so the card copies an expert it takes straight from where it lies — no thread copying it through a buffer of its own first, which takes the CPUs' memory from the experts they compute. Registered memory is page-locked, so the system keeps the experts in RAM as `experts_lock` does. `"auto"` registers nowhere: on AMD's cards it bought no speed, and where the setup's trials had left the card all but full (91 MB) the first prompt after the boot waited 15 s; on an NVIDIA card it made the prompt 9-25% slower (`MEASURED` on an RTX 5060 Ti, the answer the same). `true` registers on Linux — not on Windows; where the system refuses it, the boot is refused. |
| `igpu_cpu` | ⚗ experimental — `"auto"` by default, `"yes"`, `"no"` | On one card beside an integrated GPU — a laptop's or a desktop's Intel GPU beside its NVIDIA card — what a CPU worker would do, the integrated GPU does instead: the experts in RAM (`experts_from: "ram"`) and an OpenCL 1.2 card's embedding, read where they lie (its memory is the RAM), the processors left free. `"auto"` uses one where the machine has one and the setup allows it — no card tier, no int8 experts, no lock or registration, the experts in RAM, one card — and the CPU otherwise; `"yes"` refuses where it cannot; `"no"` keeps the CPU. Windows names an integrated GPU itself; Linux names Intel's only with `SILVANN_IGPU_CPU=1` in the environment, and otherwise leaves the work to the CPU (a container needs `--device /dev/dri`, ▶ docker/README.md). Its answers are the CPU worker's within the bench's bounds (checked with a CPU's OpenCL standing in), and it has run on a laptop's Intel GPU beside its NVIDIA card — reported, not measured here: the 35B-A3B at 12 tokens a second with its experts on the integrated GPU, 5 with them on the processors; how free it leaves the processors is not reported yet. The Qwen models'. |
| `stream` | `false` by default, `true`, or a number of positions | With the experts on the CPU and a card's tier (`card_experts_gb`, one card), read a prompt a layer at a time over up to 2,048 of its positions (`true`), or over as many as the number given: each layer's experts are streamed onto the card once for those positions, through a small ring of its own, and the card computes every one of them while the CPUs compute none. The 35B-A3B reads a 2,000-position prompt about twice as fast; its first answers are a little slower, the tier warmer after a prompt read a chunk at a time. A number holds that many positions on the card between layers — about 120 KB a position for the 35B-A3B. With the experts read from the disk (`experts_from` `"disk"`), an expert the RAM's cache does not hold is read from the pack a batch ahead of its copy to the card: the 122B-A10B held to 32 GB on a 16 GB card reads a 2,000-position prompt at 88-89 positions a second, against 31 with the same tier and no `stream`. |
| `embed_on` | `"auto"` by default, `"card"` or `"cpu"` | Where a token's row of the embedding is decoded, on one card. `"cpu"` keeps the embedding table in RAM for a CPU worker to decode — the experts' worker, or one of its own for a dense model — and only the decoded row is copied to the card, so the table takes no room on the card. `"card"` has the card read its row from RAM where it lies. `"auto"` chooses `"cpu"` on a card through OpenCL 1.2 (`nvidia_opencl1`, `intel_opencl1_igpu`), which would otherwise keep the whole table on the card and copy it across PCIe every token, and `"card"` elsewhere, where reading in place costs nothing. |
| `experts_dir` | a folder | With the experts read from the disk, where they are written when they cannot be read in place ([`users.md` §5](users.md#5-the-experts-on-the-disk)): `experts/` in the model's folder by default — another drive, say. |
| `picture_pixels` | default `4194304` (2048 × 2048) | The largest picture the boot makes room for on the card, about 23 KB a 16 × 16 patch. A larger picture is made smaller. `0` keeps no room and reads pictures on the CPU. |
| `picture_weights` | `"auto"` by default, or `"card"`, `"ram"` | Where the vision tower's 0.6 GB of weights sit. In RAM, they are written to the card a block at a time as a picture is read, so the card holds them only while it reads one. `auto` keeps them in RAM on a card — the 0.6 GB left to the model and its tier of experts, a picture about 50 ms slower (4% at 1,024 × 1,024) — and in the one memory where the worker is a CPU; `card` keeps them on the card. |
| `tensor_parallel` | set by `num_cards` | Every layer split over this many cards, each card with its share of the heads and of the MLP: the server's `num_cards` sets it ([below](#tensor-parallelism)). Still read here from a config written before `num_cards`. |
| `mtp` | `"no"` by default, or `"yes"` | The model's multi-token prediction layer, in the Qwen 3.6 packs: it drafts the token after the next one, and the model checks the draft and the next token together, as GLM's `mtp` below. A greedy answer is the same tokens either way. On the 35B-A3B, 90–92% of the drafts were kept and a 128-token answer ran at 1.12× with the experts on the CPU, but 0.91× with them on an MI50, where a check of two positions still costs about 1.8 tokens' time. One machine's every layer on one card, without a card tier of experts. It adds the MTP layer's weights (about 0.45 GB of the card for the 35B), and a sampled answer runs without it. |

### Tensor parallelism

**Developer preview: tested on AMD (gfx906) only.** `"num_cards": 2` (or 4 …) splits every layer's heads over the
machine's first cards — the runtime's `tensor_parallel`. It runs four kinds of model:

- **a dense model** (the 27B), with every layer on the cards;
- **a Qwen MoE** (the 35B, the 122B, the 397B), with its experts on the CPU (`experts_from` `"ram"` or `"disk"`,
  chosen at boot where the config does not say). A
  `card_experts_gb` tier is then that many gigabytes on each card, and a position's experts go to the cards that
  hold them, the rest to the CPU;
- **GLM**, with its experts in RAM. Each card keeps its own tier of experts, and a share of each card's slots holds
  experts every card holds: the boot times a CPU's expert against a card's and keeps 10% where the CPU is less than four
  times slower, none where it is more (two MI50s beside two Xeon E5-2680 v4: 12–15 times, none). A mask runs over the
  group, each card with its share of it, and the tier is lent the cache's rows a conversation has not reached, as on one
  card. `MEASURED` on four MI50s: 109 ms a token on one card, 100.7 on two, 80.9–86.5 on four;
- **Inkling 2 Mini**, over two cards: each card holds its half of every layer's heads and half of the experts
  (`experts_from: "card"`, as the boot chooses it there), so the whole model is on the cards and the context is what
  they hold beside it — with its cache in tiers (`kv`, below), the model's whole length. `MEASURED` on two 16 GB MI50s:
  1,048,576 positions (544,768 with `kv: "fp16"`); its prompt 186 positions a second against 169 on one card with every
  expert on it, a token 35.5 tokens a second against 39.9 — two sums over the cards each of its 48 layer applications
  cost the token more than the halves save; after 100,000 positions 87.8 positions a second and 27.0 tokens, against
  one card's 64.6 and 24.1 with its experts in RAM, its tier lent the cache.

The server refuses it at boot when:

- the cards **are not all the same size**: each card holds the same share, so the group is sized as one of them;
- the cards' memory cannot be read: `rocm-smi` or `nvidia-smi` says it;
- two cards cannot reach each other's memory (peer access);
- the cards do not split the model's heads evenly;
- a LoRA is loaded (a GLM mask runs), or the model is a ring's stage;
- for GLM: `mtp` is on, or `fused` is off;
- for Inkling 2 Mini: more than two cards — a card's heads' columns of the output must be whole blocks of 512 —, its
  experts named anywhere but on the cards, or `embed_on: "cpu"`.

Pictures are not read under tensor parallelism yet: the model boots, and a message's picture is refused. A group reads a
prompt as its one card does: GLM's, Inkling 2 Mini's and DeepSeek's a layer at a time over a slice on every card where
the boot chooses `stream`, each card streaming its share of the layer's experts; a Qwen MoE group's a chunk at a time. A conversation's state is not saved, so a conversation
brought back reads its tokens again.

**Its program:** a Qwen model's folder needs `qwen3_5_tp.lisp` in its program, Inkling 2 Mini's `inkling2_tp.lisp`;
GLM's runs the pack's own `glm5.lisp`. A
boot, or `silvann download <model>`, fetches this release's program from the pack, and a pack that does not carry the
file yet cannot run tensor parallelism.

**Which cards:** the group is the machine's first cards. Use `HIP_VISIBLE_DEVICES` (AMD) or `CUDA_VISIBLE_DEVICES` to
choose them.

**Memory:** every number of the context is per card. The `"auto"` context is what one card of the group holds beside
its share of the model. The estimate (`/cartridges/estimate`, and the UI's **New conversation**) gives two figures:

- `per_card`: each card's share of a conversation's cache;
- `bytes`: what the conversation takes in RAM when it is put away, every card's share together.

**Moving between setups:** a conversation put away under tensor parallelism comes back on one card, or on another
number of cards.

**Measured:** on 4 MI50s (gfx906) the 27B generated a token in 29.9 ms on one card, 23.1 ms on two and 24.9 ms on
four.

## Inkling 2 Mini's options

| option | values | what it sets |
|---|---|---|
| `kv` | `"tiered"` by default, or `"fp16"` | The cache of the four layers that attend the whole context — eight of a position's applications, as two of them run in the loop three times. `tiered` keeps every key and value rotated a head at a time, every position at 8 bits and the first positions and the latest in halves too: 16.6 KB a position, where `fp16` keeps every position in halves, 32.3 KB. The other layers' window of 1,024 positions is in halves either way. |
| `tiers` | `[first, hot]` | The positions `tiered` keeps in halves: the first `first`, and a window of the latest `hot` to `2·hot` that moves `hot` at a time. The default is `[256, 4096]`; `hot` is 1,280 or more — every position the position bias reaches, 1,024, and a prompt's chunk. |
| `experts_from` | `"auto"`, `"card"`, `"ram"`, `"disk"` | As the Qwen models'. Over two cards (`num_cards`) the experts are the cards', half on each. |
| `card_experts_gb` | a number | As the Qwen models': with the experts on the CPU, the card's tier of them; chosen at boot when the config does not say. |
| `prompt_rows` | `256` by default, `0` … `256` | A prompt's positions read a chunk at a time, every layer over the chunk at once; `0` reads a prompt a position at a time. |
| `stream` | chosen at boot — `4096` where the experts are on the CPU and the card holds a tier, or over two cards, else `false`; or a number of positions, at most 16,384; refused through OpenCL, where its slices gain the prompt little and part from a position at a time | As GLM's: a prompt read a layer at a time over that many of its positions, each expert streamed onto the card once a slice and computed there, the loop's passes over the slice. After 100,000 positions with its experts in 16 GB of RAM: on an RTX 5060 Ti 219.3 positions a second against 107.3, on an Instinct MI50 74.6 against 64.6. Over two cards each card its slice and its share of the experts: after 20,000 positions on two MI50 32 GB, 170.0 positions a second against 140.0 a chunk at a time. |
| `embed_on` | `"auto"` by default, `"card"` or `"cpu"` | As the Qwen models'; `"cpu"` is one card's. |
| `experts_int8` | chosen at boot, or either named — `true` with the experts on the CPU beside a card's tier where the card's family multiplies them in integers (AMD's and NVIDIA's), and with every expert on the CPU on an x86 processor; `false` with every expert on the card or over two cards, and on Arm | The experts multiplied in integers — a vector in 8 bits with one scale, a row's products one integer — on every side that computes them: the CPU, and a card's tier where its family has the integer kernels. Beside a tier, with one CPU worker (`experts_sockets` 1), each expert's product is kept apart and the card adds them once, so the answer is the one the CPU alone gives. |
| `experts_sockets` | `1` by default, or `2` | With the experts on the CPU from RAM, a CPU worker on each of two sockets, each holding half of every layer's experts in its own memory and computing the picks among them, a token's and a prompt's, the card adding the two sums. One card. A token 4 % faster on two Xeon E5 v4 with every expert on the CPU. |

## Qwen 3.8 Flash-Next's options

| option | values | what it sets |
|---|---|---|
| `experts_from` | `"auto"`, `"ram"`, `"disk"` | Where its routed experts (57 GB) are read from, as GLM's. `auto` holds them in RAM where they fit beside the server, else reads them from the disk. |
| `experts_ram_gb` | gigabytes | With `experts_from: "disk"`, how much RAM keeps the experts used. |
| `experts_ahead` | `"auto"` by default, `"no"`, or a number | As GLM's: with the experts on the disk, the next layer's likeliest experts read before it asks for them. |
| `experts_dir` | a folder | As the Qwen models'. |
| `card_experts` | `"yes"` by default, or `"no"` | With the experts in RAM or read from the disk, whether the card keeps its own tier of experts, sized at boot. |
| `card_experts_gb` | gigabytes | The tier's size, rather than the size chosen at boot — with the experts in RAM, or from the disk, its promotions then copied from the disk's cache, which keeps none of the experts the card holds (chosen at boot too). |
| `chunk` | positions, default `512`, at most `4096` | How many positions of a prompt go through a layer at once; with the experts from the disk the boot chooses `1024`. `4096` read a 20,000-position prompt at 154.9 positions a second against 93.2, its context 64,512 positions against 196,608. |
| `rows_from` | positions, default `8` | A prompt shorter than this is read a position at a time, a longer one as rows. |
| `prompt_on` | `"auto"` by default, `"cpu"` or `"card"` | Where a prompt's routed experts are computed: `card`, the ones the tier holds from it and the rest streamed onto the card a batch ahead, the CPU left to other conversations; `cpu`, the CPU's. `auto`: the card where the boot allows it — a conversation a card, one CPU worker, the experts in RAM or read from the disk. From the disk an expert the RAM's cache does not hold is read from the pack first: on an RTX 5060 Ti a 2,000-position prompt at 87 positions a second against 30 on the CPU held to 32 GB, 97 against 30 at 62 GB, the tokens after it as fast; on an MI50 1.4×, its tokens 3-5% slower. |
| `card_from` | positions, default `128` | With the prompt on the card, a chunk shorter than this is the CPU's: below it the card was slower. |
| `stream` | chosen at boot — `4096` where the prompt's experts are the card's (`prompt_on`), else `false`; `true` (eight chunks), or a number of positions; not through OpenCL | A prompt read a layer at a time over a slice of that many positions: every chunk's mixer and router in order, then the layer's experts once over all the slice's rows, each expert crossing to the card once a slice where read a chunk at a time it crosses once a chunk, then every chunk's close. The slice's room comes out of the context: on an Instinct MI50 16 GB with the experts in RAM 158,720 positions against 206,848 without it. On an Instinct MI50 a 1,135-position prompt in slices of 512 read 1.28 times as fast as in chunks with the experts in RAM, 1.30 from the disk. |
| `sockets` | `1` by default, or `2` | The experts split over two CPU sockets, a worker on each, every expert in RAM. |
| `experts_int8` | chosen at boot, or either named — `true` beside a card's tier where the card's family multiplies them in integers (AMD's and NVIDIA's), and with no tier on an x86 processor; `false` on Arm; with `sockets` 2 always `false` | The routed experts multiplied in integers — a vector in 8 bits with one scale, a row's products one integer — on the CPU, and on the card (its tier, a prompt's experts there) where its family has the integer kernels: a token's and a prompt's alike. Beside a tier, or with `experts_sockets` 2, each expert's product is kept apart and the card adds them once, so the answer is the one the CPU alone gives. |
| `experts_sockets` | `1` by default, or `2` | With the experts in RAM, a CPU worker on each of two sockets, each holding half of every layer's experts whole in its own memory (`sockets` splits each expert) and computing a token's picks among them; a prompt's experts are then the card's (`prompt_on`). One card of one seat. ⚠ Slower than one worker for now, as the Qwen models'. |
| `ngram_from` | `"auto"` by default, `"ram"`, `"cache"`, `"disk"` | Where its n-gram memory's table (the pack's `ngram/`, 51 GB) is read from, about 16 rows a token at random places in it. `ram` copies it into RAM as the server starts, and no token reads it from the disk; `cache` reads it through once as the server starts, so it is in the system's file cache, which gives the memory back to other programs as they need it, and each row is then read as `disk` reads it — from the cache, or from the disk where the cache gave its page away; `disk` reads each row from the pack as a token asks for it, through the system's file cache — on a slow disk that sets the pace of the answer. `auto`: RAM where the table fits beside the experts' memory (`experts_from`), the server's own and a tenth of what the process may hold for the system — with every expert in RAM, about 130 GB of RAM available — else the disk. On Windows `auto` is `cache` where the table fits beside the experts' memory and the server's own — about 117 GB available with every expert in RAM — else the disk: Windows sets a copy's whole size aside in its memory and page file as it is made, beside an NVIDIA card's memory, which it counts there too, and the file cache it counts not at all. With `experts_from` `"disk"` and no `experts_ram_gb`, `ram` leaves the table's room out of the experts' cache. The answer is the same either way. With the table on a spinning disk, a 2,000-position prompt and 128 tokens on an MI50 (the experts in RAM, a 10 GB tier): 10.9-11.0 tokens a second read from the disk, 18.0-19.7 from RAM; its copy into RAM took about 4 minutes from that disk, 40 s from an NVMe array. |

With `ngram_from` `"disk"`, keep the pack on an NVMe drive.

## GLM 5.3 Flash's options

| option | values | what it sets |
|---|---|---|
| `experts_from` | `"auto"`, `"card"`, `"ram"`, `"disk"` | Where the routed experts (142 GB) of the layers this machine runs are. `card`: every one of them on the card, written there at boot, the card computing every pick — no RAM for them, no tier, no warming up. A whole GLM's 142 GB fits no card; a ring's machine running a few layers does — seven MoE layers are 24 GB, which a 32 GB card holds. Not with a group of cards (`num_cards`), `card_experts_gb`, `stream` or `mtp`. `ram` holds them in RAM, the card a tier of them (`card_experts_gb`). `disk` reads them from a file as they are needed and keeps the ones used in the engine's memory (`experts_ram_gb` sets how much), the card a tier of them. `auto`: the card where it holds them beside the whole context; else RAM when the available memory holds them with about 3 GB to spare, which is about 145 GB; else the disk. `experts_on`, from before 1.8.0, is still read: `"card"` is `"card"` here, `"cpu"` the other three. |
| `experts_ram_gb` | gigabytes | With `experts_from: "disk"`, how much RAM keeps the experts used. |
| `experts_ahead` | `"auto"` by default, `"no"`, or a number | With `experts_from: "disk"`, how many of the next MoE layer's experts are read before it asks for them: each MoE layer's router also guesses the next one's picks, and the experts it guesses best that are not in memory are read while the layer computes. `auto` reads as many as the disk starts in that time, one or two: from a 9 GB/s array with 8 GB of experts in RAM, two, and the answer 12% faster. The answer is the same either way. |
| `chunk` | positions, default 256 | How many positions of a prompt go through a layer at once. With the experts on the disk 1024 reads a prompt faster, and is chosen at boot. |
| `experts_dir` | a folder, or a list of them | As the Qwen models'. Over two sockets the model's folder keeps each socket's share of the experts in its `experts/` and frees them from the layers' files: split there at the first boot over two sockets and put back at the first boot over one, a layer at a time, so the disk needs one layer's experts spare — `silvann split MODEL` and `silvann stitch MODEL` do either ahead of a boot. A folder reached through a symbolic link, or on a filesystem that cannot free part of a file, stays whole and keeps the shares beside it. A list of two: each socket's share read from a file in its own folder — a drive on that socket, such as its persistent memory — written there at the first boot, or ahead of it by `silvann split MODEL DIR0 DIR1`, which also writes the rest of the pack beside the first, so `silvann stitch DIR0 DIR1 OUT` puts the pack back together from them; the model's folder then stays whole. |
| `sockets` | `1`, `2` | The CPU sockets the experts are split over. By default, all of them; `1` keeps one on a two-socket machine, the folder then put back whole (▶ `experts_dir`). |
| `experts_int8` | `true` by default on an x86 processor (with AVX2 or AVX-512, where no card's tier is beside the experts), `false` with AVX2 or AVX-512 beside a tier and on Arm, or either named | The experts multiplied in integers on the CPU: faster, and slightly less exact. |
| `experts_lock` | `false` by default, or `true` | With the experts copied into RAM (`experts_from: "ram"`), lock them there, so the system never swaps them out to keep files cached (Linux's `mlock`). The boot refuses where the experts are more than the process may lock (`ulimit -l`): raise `memlock` for the user in `/etc/security/limits.conf` and log in again. The system setting `vm.swappiness` 1 makes the system unwilling to swap any process out, though it does not forbid it. |
| `experts_register` | `"auto"` by default, `true` or `false` | With a card's tier (`card_experts_gb`) fed from the experts in RAM, register that RAM with the card, so the card copies an expert it takes straight from where it lies — no thread copying it through a buffer of its own first, which takes the CPUs' memory from the experts they compute. Registered memory is page-locked, so the system keeps the experts in RAM as `experts_lock` does. `"auto"` registers nowhere, as the Qwen models'. `true` registers on Linux, not on Windows — where the experts are split between sockets each is still copied a row at a time through the buffer, however it is registered; where the system refuses it, the boot is refused. |
| `card_experts` | `"yes"` by default, or `"no"` | With the experts in RAM or read from the disk, whether the card keeps its own tier of experts, sized at boot. |
| `card_experts_gb` | gigabytes | The tier's size, rather than the size chosen at boot. |
| `stream` | chosen at boot — `4096` where the experts are on the CPU and the card holds a tier, else `false`; `true`, or a number of positions | As the Qwen models', with a tier on one card: each expert streamed onto the card once for that many of a prompt's positions and computed there. After 100,000 positions on a 16 GB card with 32 GB of RAM, 102.6 positions a second against 14.2 on the CPU. A number of positions as long as the prompt streams each layer's experts once for the whole of it: a 10,000-position prompt about 1.6 times as fast with `10240` as with `true`. The positions held on the card between layers take about 320 KB each — 3.3 GB at 10,240. |
| `lend_cache` | `true` by default, or `false` | As the Qwen models': the tier also holds experts in the latent cache's rows a conversation has not reached. |
| `tensor_parallel` | set by `num_cards` | Every layer split over this many cards, a tier of experts on each ([below](#tensor-parallelism)): the server's `num_cards` sets it. |
| `picture_pixels` | default `4194304` | As the Qwen models'. |
| `embed_on` | `"auto"` by default, `"card"` or `"cpu"` | As the Qwen models': the first socket decodes a token's row of the embedding from the table in its RAM, and the card copies the row across. `"cpu"` is one card's. |
| `mtp` | `"no"` by default, or `"yes"` | The model's multi-token prediction layer, which is in every GLM pack: it drafts the token after the next one, and the model checks the draft and the next token together, keeping the draft when it is the token the model would have picked. A greedy answer is the same tokens either way; whether it is faster depends on the machine and the context. Through the server, a 33-token chat prompt and 159 tokens of answer: 1.18× on two Xeon sockets with the experts in RAM, 0.99× on one socket with the experts from the disk. On a 1,600-token prompt it was slower, 0.92–0.94×, though 81% of the drafts were kept: a check reads both positions over the whole context. A sampled answer runs without it, for now. It adds the MTP layer's weights (about 127 MB of the card) and its experts beside the others, about 141 MB of the card for the check, and to the prompt about 8–12 ms a position (about +10%). |

### Options for measuring

These are for measuring the engine rather than for use: their defaults are the ones to run with. The card's tier
takes its own measures at boot, none of them a config's.

| option | family | what it sets |
|---|---|---|
| `fused_moe` | Qwen MoE | `true` by default: the MoE as one verb over the rows' table; `false` as three. |
| `mtp_rows`, `mtp_pairs` | Qwen MoE | With `mtp` and the experts on the CPU, how a draft's check hands the CPU its two positions: as two rows (`mtp_rows`, off: 0.84× on the 35B) or both in one call a site (`mtp_pairs`, on: 1.12×). |
| `grid` | GLM | `true` by default: a token as one program over both workers, the card's and the CPU's. |
| `fused` | GLM | `true` by default: a layer as the model package's verbs. `false` runs it as nn's words, without a card tier or a mask. |
| `mtp_hidden` | GLM | `"hn"` by default: which head state the MTP layer reads, after the final norm (`hn`) or before it (`hm`). |
| `layers` | every family | A run of the layers. The server sets it from `pipeline_parallelism_layers`; a config does not. |

## ERNIE 5.5 Flash Preview's options

What a config leaves out is chosen at boot, as for the other models; what the boot chooses for ERNIE has not been
measured yet, and its rates in [`models.md`](models.md#ernie-55-flash-preview) name every option.

| option | values | what it sets |
|---|---|---|
| `experts_from` | `"auto"`, `"ram"`, `"disk"` | Where its routed experts (135 GB) are. `ram` copies them into RAM; `disk` reads them from the pack as they are needed and keeps the ones used in RAM (`experts_ram_gb` sets how much). `auto`: RAM where they fit beside the server, else the disk. |
| `experts_ram_gb` | gigabytes | With `experts_from: "disk"`, how much RAM keeps the experts used. |
| `card_experts_gb` | gigabytes | A tier of the experts picked most on the card, promoted from RAM (or the disk's cache there) as they are picked: the card computes a position's picks it holds while the CPU computes the rest. On an Instinct MI50 32 GB with every expert in RAM, 6 GB of it answered at 11.3 – 11.4 tokens a second against 7.2 – 7.5 with none. |
| `card_line` | picks, 1 or more | Beside a tier, the picks in a prompt's chunk past which an expert is promoted; measured at boot where the config does not name it. |
| `rows` | `128` by default, `0` … `4096` | A prompt's positions read a chunk at a time, every layer over the chunk at once, the chunk's experts run once each over the rows that picked them; `0` reads a prompt a position at a time. |
| `stream` | `true` (eight chunks), a number of positions, at most 16,384, or `false`; refused through OpenCL | Beside one card's tier, a prompt read a layer at a time over a slice of that many positions, each expert crossing to the card once a slice and layer and computed there with the tier's. On an Instinct MI50 32 GB with a 6 GB tier, a 3,043-position prompt at 67.7 – 69.5 positions a second against 38.4 – 38.5 without it. Without a tier the prompt is read as `rows` reads it. |
| `words` | `false` by default, or `true` | Each layer written in the program over nn's own words (`lisp/ernie5_words.lisp`, `ernie5_rows.lisp`) in place of the model package's verbs: a program to read, the same layer. |
| `experts_int8` | chosen at boot, or either named — `true` beside a card's tier where the card's family multiplies experts in integers (AMD's and NVIDIA's), and with every expert on the CPU on an x86 processor; `false` elsewhere | The routed experts multiplied in integers — a vector in 8 bits with one scale, a row's products one integer — on the CPU and on the card's tier. Beside a tier each expert's product is kept apart and the card adds them once, so the answer is the one the CPU alone gives. |
| `tensor_parallel` | set by `num_cards` | Card 0 the whole model and its tier, every other card a tier of experts alone (`group_experts_gb` its size); a prompt's chunk then has its experts on the CPU. Written, and not yet run. |

## DeepSeek-V4.1-Flash's options

| option | values | what it sets |
|---|---|---|
| `experts_from` | chosen at boot; `"ram"`, `"disk"` | Where its routed experts (272 GB, 6.8 GB a layer) are. `ram` copies every layer's into RAM. `disk` reads every layer's from the pack as they are needed, straight from the drive, and keeps the ones used in the engine's memory (`experts_ram_gb` sets how much). At boot: `ram` where every layer fits beside the server's own memory, a spare and a tenth of what the process may hold (for the system and the files read in place), otherwise `disk`; a pack from before v0.18.1 is refused from the disk: download it again. |
| `experts_ram_gb` | gigabytes | With `experts_from: "disk"`, how much RAM keeps the experts used. By default, what the process may hold less a quarter of it (at least 3 GB, at most 4 GB) kept for everything else. |
| `sockets` | chosen at boot; `1`, `2` | The CPU sockets the experts are split over, a worker on each holding its part of every expert (1,024 and 1,280 of its 2,304 inner rows). By default two where the machine has two — every expert in RAM or read from the disk, no group of cards — the folder split for them (▶ `experts_dir`); `1` keeps one, the folder then put back whole. |
| `experts_dir` | a folder, or a list of two | One socket reads the experts from the pack in place. Over two sockets, from RAM or the disk, the model's folder keeps each socket's share in its `experts/`, split and put back a layer at a time as GLM's; a list of two names a folder a socket, as GLM's, and the model's folder stays whole. |
| `engram_from` | a folder | Where the n-gram memory's tables (203 GB) are read from, a row at a time: by default the pack's `engram/`. Another folder — on a faster drive — holds the same two files and their index. |
| `engram_in` | `"auto"` by default, `"ram"`, `"cache"`, `"disk"` | Where the n-gram memory's tables are held. `ram` copies them from `engram_from` into RAM as the server starts — the tables of the layers this machine runs, 101 GB a layer — and no token reads them from the disk; `cache` reads them through into the system's file cache, as Flash-Next's `ngram_from` does; `disk` reads each row from the files as a token asks for it. `auto`: RAM where they fit beside the experts' memory, the server's own and a tenth of what the process may hold — about 530 GB of RAM available with every expert in RAM — else the disk; on Windows `cache` where they fit beside the experts' memory and the server's own, else the disk. With `experts_from` `"disk"` and no `experts_ram_gb`, `ram` leaves the tables' room out of the experts' cache; at boot, the experts are placed in what the tables leave. The answer is the same either way. |
| `experts_int8` | `true` by default on an x86 processor (with AVX2 or AVX-512, where no card's tier is beside the experts), `false` with AVX2 or AVX-512 beside a tier and on Arm, or either named | The experts multiplied in integers on the CPU: faster, and slightly less exact. |
| `experts_lock` | `false` by default, or `true` | As GLM's: the layers copied into RAM are locked there. |
| `experts_register` | `"auto"` by default, `true` or `false` | As the Qwen models': `true` registers the layers copied into RAM with the cards' tiers on Linux; `"auto"` registers nowhere. |
| `embed_on` | `"auto"` by default, `"card"` or `"cpu"` | As the Qwen models': the CPU worker decodes a token's row of the embedding, and the card copies it across. `"cpu"` is one card's. |
| `card_experts_gb` | chosen at boot; gigabytes | A tier of the experts used most on the card, promoted from RAM as they are picked, which the card computes while the CPU computes the rest. Chosen at boot where every expert is in RAM — the largest the card holds beside the context — and where they are read from the disk, promoted from the cache each socket keeps, which then keeps none of the experts the card holds; `0` none. Over two sockets an expert's copy is put together from both sockets' parts; with `multi_user` `"yes"` over several cards each card keeps its own. |
| `chunk` | positions, default 128 | How many positions of a prompt go through a layer at once. |
| `stream` | chosen at boot — `4096` where the card holds a tier, else `false`; or a number of positions, at most 4,096 | As GLM's: a prompt read a layer at a time over that many of its positions, each expert streamed onto the card once a slice and computed there — over one CPU socket or two, each socket's part read into its own cache and joined on the card. The slice takes about 1.4 GB of the card at 4,096. After 100,000 positions on a 16 GB card with 62 GB of RAM, 49.2 positions a second against 7.1 on the CPU; on two Gold 6252 with every expert in their 384 GB of RAM, a CPU worker on each socket, 48.3. Over two cards (`cards`) each card its slice and its share of the layer's experts: after 20,000 positions on two MI50 32 GB, the experts from an NVMe RAID0, 47.5 positions a second against 25.8 a chunk at a time. With a conversation a card (`multi_user` "yes") each card its own slice: on two MI50 16 GB, eight of its layers in RAM, an 8,192-position prompt 364 positions a second against 64 – 75 a chunk at a time, and two at once 697 together against 67 – 80; two conversations on one card read their prompts a chunk at a time. |
| `picture_pixels` | default `4194304` | Room on the card for its vision tower: its planes and the scratch of the largest picture, about 620 MB. A picture is at most 1,024 tokens (about 1.8 megapixels, a token a 3 × 3 block of 14-pixel patches) whatever the value; a smaller one makes room for fewer, and a picture is then made smaller to fit. `0` keeps none, and a message's picture is refused. |

It reads pictures, not videos. Its options for measuring, whose defaults are the ones to run with:

| option | what it sets |
|---|---|
| `cards` | The machine's cards that split every layer, as a list: the server's `num_cards` sets it, its first cards. On two MI50s no faster, the CPU's experts being its time. |
| `card` | `0` by default: the card it runs on, without `cards`. |
| `card_experts` | `0` by default: experts 0 to n − 1 of every layer kept on the cards, a fixed share rather than a tier, each card its part of their width, copied from RAM at the boot. Not with `card_experts_gb`, nor with the experts read from the disk. |
| `socket` | One CPU socket for the routed experts — its threads and its memory — rather than the whole machine, as a stage of a pipeline a socket. |
| `layers` | As the others'. |

## Ministral 3 14B's options

Ministral's cache is every position in halves, about 625 positions a 100 MB of the card, so `"auto"` gives it what the
card holds beside it: on a 16 GB card about 32,000 positions beside its D4. It takes two options:

| option | values | what it sets |
|---|---|---|
| `embed_on` | `"auto"` by default, `"card"` or `"cpu"` | As the Qwen models': `"cpu"` has a CPU worker of its own decode a token's row of the embedding, and the card copies the row across. `"auto"` chooses `"cpu"` through OpenCL 1.2 (`nvidia_opencl1`, `intel_opencl1_igpu`), where the card would otherwise copy the whole table (671 MB, in both packs at 8 bits) across PCIe both ways every token, and `"card"` elsewhere. It needs the pack's `lisp/mistral3_cpu.lisp`; with a pack fetched before it, `"auto"` keeps the table on the card. |
| `boot` | `"auto"` by default, `"program"` or `"python"` | As the Qwen models': `program` stands the model up by `lisp/mistral3_load.lisp`, `python` by the deprecated loader. `auto` is the program except with the embedding on the CPU (`embed_on` `"cpu"`, which `"auto"` chooses through OpenCL 1.2), which only the loader stands up. |

## Examples

**The 35B with its experts on the CPU, in RAM, and older positions at 4 bits:**

```json
{ "max_context": 131072, "options": { "experts_from": "ram", "tiers": [256, 4096, 65536] } }
```

**The 27B over two cards of one size:**

```json
{ "max_context": "auto", "num_cards": 2 }
```

**GLM with its experts in RAM and the card's tier at 18 GB:**

```json
{ "max_context": 65536, "options": { "experts_from": "ram", "card_experts_gb": 18 } }
```

**GLM with its experts on an NVMe drive:**

```json
{ "max_context": 65536, "options": { "experts_from": "disk" } }
```

**Greedy answers, no thinking, no tool:**

```json
{ "sampler": null, "thinking": false, "tools": "no" }
```
