"""DEEPSEEK-V4.1-FLASH — four residual streams, attention over a window and compressed latents, 384 experts — on a card
and the CPU (NN-95).

The card (worker 0) holds every matrix a token always uses — the attention, the shared experts, the routers, the
hyper-connections and the head — and reads a token's row of the embedding from a table in RAM; the CPU (worker 1) holds
the routed experts in its own memory and runs the six a token picks. A position is ai_deepseek_4's sites a layer after
another (▶ `src/packages/ai_deepseek_4/`), each site collapsing the streams by the mix its previous site wrote:
```
  card   (ai_deepseek_4__attention streams at{l} pos)       the window's ring, a sink a head, the grouped output
  card   (ai_deepseek_4__route streams mo{l} hand picks)    the router's six picks and the rotated input in the hand
  CPU    xf{l}: (ai_deepseek_4__experts ...)                 the hand copied over, the six experts, their weighted sum
  card   (ai_deepseek_4__shared hand mo{l}) · (ai_deepseek_4__close streams mo{l} routed)
```
A compressing layer attends its window and its source's compressed latents — all of them up to `index_topk` (512), and
past that the best 512 its index source's indexer scores; past the 16,384 latents layer 20's 2,048 blocks of 8 hold,
the index sources after it score only inside the blocks it keeps, the newest always among them (the package's CAND__*,
▶ `src/docs/design/deepseek_v41.md` ③). A picture is a span of rows from its tower on the card (▶ vision_ds4.py),
routed by each layer's bias for pictures and left out of the n-gram memory. The n-gram memory (engram, layers 1 and 14) is
hashed and its rows read on the host each position (▶ `engram_ds4.py`), from the tables' files — the pack's `engram/`, or
the folder `engram_from` names. The routed experts are on one CPU worker, or on a worker a socket (`sockets`), each its
part of every expert's inner width in whole rotation blocks: 2304 as 1,024 and 1,280.

Every matrix is a TurboQuant record rotated along its input, so each gemv is handed its input rotated; the lossless ones
(d = 16: the routers, the maps, the norms, the sinks) take it as it is.

⭐ THE STREAMS ARE FLOATS — and the collapse a site norms, and the head's: a sink token's pass fp16's range (the
begin-of-sentence token's largest |stream| 48,104 after layer 20, 307,505 after layer 39 in the model's own code,
`MEASURED` node03 2026-10-21, measurements/2026-10-21_deepseek_streams_fp32_node03.md), which DeepSeek's bf16 holds and a
half does not. A sublayer's input is normed before it is a half, and its output is added to the streams as a float.
"""
import contextlib
import json
import os
import pickle
import threading

import numpy as np

from . import census, experts_file, expert_tier, progress, ram_table, sampling
from .generate import STOPS_MOST, Generates
from .machine import CPU_FAMILIES, EngineError, OPENCL1_FAMILIES, own_memory
from .model_folder import NL, NoRoom, Refused, retired_value

ARCHITECTURES = ("deepseek_v41_text",)
CARD = 0                           # the first card is worker 0; the CPU worker comes after the cards (`self.CPU`)
EXPERT = "mlp.experts.%d.%s_proj.weight"
MIX_BYTES = 256                    # ▶ AI_DEEPSEEK_4__MIX_BYTES


def _half(a):
    return np.asarray(a, dtype="<f2").tobytes()


def angles(n, rot, theta, original=0, factor=1.0, beta_fast=32, beta_slow=1):
    """The rotary's cosines and sines of positions 0 .. n: a row of `rot` floats a position — `rot/2` cosines, then the
    sines — as the model's `precompute_freqs_cis` makes them, in fp32: with `original` > 0, YaRN — the dimensions whose
    wavelength fits the training context keep their frequency, those far past it are divided by `factor`, and the band
    between is faded across. `MEASURED` 2026-10-18 node-01: within one fp32 ulp (6e-8) of the model's own at θ 10,000
    and at θ 160,000 with YaRN (factor 16 over 65,536), 4,096 positions."""
    import math
    freqs = (1.0 / (np.float32(theta) ** (np.arange(0, rot, 2, dtype=np.float32) / np.float32(rot)))).astype(np.float32)
    if original > 0:
        dim = lambda turns: rot * math.log(original / (turns * 2 * math.pi)) / (2 * math.log(theta))
        low, high = max(math.floor(dim(beta_fast)), 0), min(math.ceil(dim(beta_slow)), rot - 1)
        ramp = np.clip((np.arange(rot // 2, dtype=np.float32) - low) / max(high - low, 1e-3), 0, 1).astype(np.float32)
        smooth = (1 - ramp).astype(np.float32)
        freqs = (freqs / np.float32(factor) * (1 - smooth) + freqs * smooth).astype(np.float32)
    a = np.outer(np.arange(n, dtype=np.float32), freqs).astype(np.float32)
    return np.concatenate([np.cos(a), np.sin(a)], axis=1).astype("<f4")


class DeepSeek4(Generates):
    PROGRAM = ("sampling", "generate")       # the model folder's lisp/ files (▶ `ModelFolder.program`)
    SAMPLES_ON_CARD = True
    # ⛳ AN ANSWER A TOKEN AT A TIME FROM THE HOST: the n-gram memory's rows are hashed and read on the host before each
    #   position (`engram_rows`), which `generate`'s loop on the card would leave the last position's — so a session steps
    #   every token (▶ session.py's `GENERATES`)
    GENERATES = False

    def __init__(self, folder, machine, max_context=512, layers=None, experts_int8=None, engram_from=None,
                 experts_from="ram", experts_ram_gb=None, experts_dir=None, experts_lock=False, experts_register="auto", socket=None, card=0, cards=None,
                 card_experts=0, chunk=128, card_experts_gb=0, card_shared="auto", card_landing="auto", card_landing_line=3,
                 picture_pixels=1 << 22, embed_on="auto", seats=1, seat_cards=None, sockets=None, engram_in="auto", stream=False):
        # ⭐ A PROMPT READ LAYER-MAJOR, ITS EXPERTS STREAMED ONTO THE CARD (`stream`, NN-115 ③, NN-224 — ▶ glm5.py's and
        #   qwen3_5.py's `_prefill_streamed`): a slice of SLICE_CHUNKS chunks, every layer once over it — each chunk's
        #   n-gram memory, attention and router, then the layer's routed experts once over all the slice's rows on the card,
        #   the tier's and the rest through its ring, then each chunk's close. `true` eight chunks, a number as many as it
        #   needs. The plan makes the ring and the slice only where the card holds a tier (▶ `_plan`); else the CPU's prompt
        self.STREAM_ASKED = bool(stream) and bool(int(chunk)) and not card_experts
        self.SLICE_CHUNKS = (8 if stream is True else max(1, -(-int(stream) // int(chunk)))) if self.STREAM_ASKED else 1
        self.SLICE_ROWS = int(chunk) * self.SLICE_CHUNKS
        if self.STREAM_ASKED and self.SLICE_ROWS > 4096:
            raise Refused("a streamed slice is at most 4,096 rows (ai_deepseek_4's AI_DEEPSEEK_4__ROWS_MAX), not %d"
                          % self.SLICE_ROWS)
        self.T_STREAM = self.T_SLICE = self.SLICE = self.SLICE_AT = None
        self.SLICE_ATS = {}
        if folder.architecture not in ARCHITECTURES:
            raise Refused("%s is a %r model, not one of %s" % (folder.path, folder.architecture, ARCHITECTURES))
        # ⭐ SEATS (NN-155 ④, as the Qwen MoE's): `seats` conversations held on a card at once, the weights one — what each
        #   is checked against comes once the rest is known (▶ before `_plan`)
        if not isinstance(seats, int) or isinstance(seats, bool) or not 1 <= seats <= self.SEATS_MOST:
            raise Refused("seats is a count from 1 to %d, not %r" % (self.SEATS_MOST, seats))
        self.CARD_SEATS = seats                  # a card's seats; every card's, SEATS (▶ `seat_cards` below)
        c, b = folder.config, folder.bundle
        self.folder, self.m, self.b, self.c = folder, machine, b, c
        self.H, self.LAYERS, self.MULT = c["hidden_size"], c["num_hidden_layers"], c["hc_mult"]
        self.ITERS, self.HC_EPS, self.EPSILON = c["hc_sinkhorn_iters"], float(c["hc_eps"]), float(c["rms_norm_eps"])
        self.QH, self.HD, self.RD = c["num_attention_heads"], c["head_dim"], c["qk_rope_head_dim"]
        self.QR, self.OR, self.G, self.W = c["q_lora_rank"], c["o_lora_rank"], c["o_groups"], c["sliding_window"]
        self.EXPERTS, self.TOPK, self.MINTER = c["n_routed_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"]
        self.RSCALE, self.LIMIT, self.THETA = float(c["routed_scaling_factor"]), float(c["swiglu_limit"]), float(c["rope_theta"])
        if c.get("scoring_func") != "sqrtsoftplus" or c.get("n_shared_experts") != 1:
            raise Refused("the router is %r with %r shared experts — this family runs sqrtsoftplus with one"
                          % (c.get("scoring_func"), c.get("n_shared_experts")))
        self.RATIO = list(c["compress_ratios"])[:self.LAYERS]
        self.ENGRAM = set(c.get("engram_layer_ids", ()))
        self.SOURCES = list(c["kv_source_layer_ids"])
        self.INDEXERS = list(c["index_source_layer_ids"])
        self.TOPK_C = int(c["index_topk"])
        self.IH, self.ID = int(c["index_n_heads"]), int(c["index_head_dim"])
        self.CAND_FROM = int(c.get("candidate_source_layer_id", -1))
        self.CAND_BLOCKS, self.CAND_BLOCK = int(c.get("candidate_topk_blocks", 0)), int(c.get("candidate_block_size", 0))
        self.CAND_REACH = self.CAND_BLOCKS * self.CAND_BLOCK
        rs = c.get("rope_scaling") or {}
        self.YARN = dict(theta=float(c["compress_rope_theta"]), original=int(rs.get("original_max_position_embeddings", 0)),
                         factor=float(rs.get("factor", 1.0)), beta_fast=rs.get("beta_fast", 32), beta_slow=rs.get("beta_slow", 1))
        self.max_context = max_context
        self.run_layers = list(range(self.LAYERS)) if layers is None else list(layers)
        self.ENG = None
        if any(l in self.ENGRAM for l in self.run_layers):
            # ⭐ THE TABLES IN THE PACK: `engram/` beside its layers (the checkpoint's two shards that hold them, ~190 GiB,
            #   and their index) — so a pack stands alone; `engram_from` names another folder of them (a faster drive)
            if engram_from is None and os.path.isfile(os.path.join(folder.path, "engram", "model.safetensors.index.json")):
                engram_from = os.path.join(folder.path, "engram")
            if engram_from is None:
                raise Refused("layers %s read the n-gram memory: the pack has no engram/, and engram_from names no folder of "
                              "its tables" % sorted(self.ENGRAM))
            from .engram_ds4 import Engram
            # the rows of the engram layers this machine runs alone are read, and held (▶ `engram_in`)
            self.ENG = Engram(c, os.path.join(folder.path, "tokenizer.json"), engram_from,
                              used=[l for l in self.ENGRAM if l in self.run_layers])
        if engram_in not in ram_table.WHERE:
            raise Refused("engram_in is %s, not %r" % (", ".join("'%s'" % w for w in ram_table.WHERE), engram_in))
        self._engram_in = engram_in              # where the tables are held: chosen once the experts' memory is (▶ below)
        for l in self.run_layers:
            r = self.RATIO[l]
            if r and self.source(l) not in self.run_layers:
                raise Refused("layer %d reads layer %d's compressed latents, which this machine does not run" % (l, self.source(l)))
            if r and self.indexer(l) not in self.run_layers:
                raise Refused("layer %d reads layer %d's selection of latents, which this machine does not run" % (l, self.indexer(l)))
            # ⭐ THE CANDIDATE BLOCKS: past CAND_REACH latents the candidate source keeps its best blocks, and an index source
            #   after it scores only those (▶ the package's CAND__*), reading the source's list at the same ratio
            if r and self.candidate_role(l) == 2:
                if self.CAND_FROM not in self.run_layers:
                    raise Refused("layer %d scores inside layer %d's candidate blocks, which this machine does not run"
                                  % (l, self.CAND_FROM))
                if r != self.RATIO[self.CAND_FROM]:
                    raise Refused("layer %d reads its candidates at ratio %d, its candidate source at %d" % (l, r, self.RATIO[self.CAND_FROM]))
        if self.MINTER % 2 or (self.QH * self.HD) % self.G:
            raise Refused("the shapes do not divide: inner %d, %d heads of %d in %d groups" % (self.MINTER, self.QH, self.HD, self.G))
        g = pickle.load(open(os.path.join(folder.path, "global.pkl"), "rb"))
        self.global_ = g
        self.head_rec, self.emb_rec = g["lm_head.weight"], g["model.language_model.embed_tokens.weight"]
        self.VOCAB = int(self.head_rec["rows"])
        # ⭐ THE CARDS — one (`card`, which of the machine's), or a TENSOR-PARALLEL GROUP of them (`cards`): each card holds
        #   its share of every layer's query heads and output groups and of the shared expert's inner width, and the same
        #   columns of the matrices back, so its attention and its MoE are partial sums the verbs add over the cards' own
        #   memory (▶ nn's contracts/objects/partials.cuh). The rest — the window's ring, the compressor, the indexer, the
        #   router, the hyper-connections, the n-gram memory — every card runs whole, the same on each. Card 0 embeds and
        #   runs the head, and hands the CPU its picks. ▶ `_cut`
        self.CARD_DEVS = [int(card)] if cards is None else [int(x) for x in cards]
        self.P, self.GROUP = len(self.CARD_DEVS), 0
        self.CPU = self.P                         # the CPU worker: after the cards
        # ⭐ A CONVERSATION A CARD (`seat_cards`, the boot's num_cards with multi_user "yes", ▶ `with_cards`), as the Qwen MoE's
        #   `cards`: each card the whole dense model and its own seat, a card a worker, the CPU worker after the cards the
        #   routed experts of every card's. Card k's program is card 0's, its buffers and tables bound under the program's
        #   own names and frozen in its seat's views, each card's over the one after's and card 0's last (▶
        #   `_load_seat_cards`). A group (`cards`) is one conversation over its cards; this is one a card. With
        #   `card_experts_gb` each card keeps a tier of its own, inclusive, promoted by its one conversation's picks (NN-167).
        self.NC = 1
        if seat_cards is not None:
            sc = list(seat_cards)
            if len(sc) < 2 or len(set(sc)) != len(sc) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0
                                                                 for x in sc):
                raise Refused("seat_cards is a list of two cards or more, each once, not %r" % (seat_cards,))
            if cards is not None:
                raise Refused("cards is a group's, one conversation over them, and seat_cards a conversation a card: not both")
            if seats > 1:
                raise Refused("a conversation a card takes a seat a card (seats 1)")
            self.CARD_DEVS, self.NC, self.CPU = sc, len(sc), len(sc)
        self.SEATS = self.NC * self.CARD_SEATS   # every seat: card k's seat s is seat k·CARD_SEATS + s (▶ `place`)
        # the card a seat's chain goes on on, as the programs name it: card 0, or — a conversation a card — SEAT_CARD,
        #   which each card's views bind to its own (▶ `_load_seat_cards`)
        self.CHAIN_CARD = "SEAT_CARD" if self.NC > 1 else str(CARD)
        self._histories = [[] for _ in range(self.SEATS)]   # each seat's conversation's tokens (▶ `history`)
        n512, tail = divmod(self.MINTER, 512)
        if self.QH % self.P or self.G % self.P or n512 % self.P:
            raise Refused("%d cards do not split %d heads, %d output groups and %d 512-blocks of the shared expert evenly"
                          % (self.P, self.QH, self.G, n512))
        self.QHC, self.GC = self.QH // self.P, self.G // self.P
        # ⛳ THE SHARED EXPERT'S INNER WIDTH IN WHOLE ROTATION BLOCKS: nn rotates a width in 512-blocks, then a 256 and a 128
        #   tail (2304: four 512s and a 256), so a card's part is whole 512-blocks and the last card's also has the tail —
        #   rotated alone it is rotated as the whole was (two cards: 1024 and 1280)
        each = 512 * (n512 // self.P)
        self.I_AT = [s * each for s in range(self.P)]
        self.I_OF = [each + (tail if s == self.P - 1 else 0) for s in range(self.P)]
        # the routed experts' CPU worker: the whole machine, or — `socket` k, a stage of a pipeline a socket — that socket's
        #   device, its threads and its memory on that socket's node (▶ x86_avx2's devices: 0 the machine, 1 + k a socket)
        self.CPUS = [dict(w=self.CPU, dev=0 if socket is None else 1 + int(socket), part=0)]
        # ⭐ THE EMBEDDING ON THE CPU (as Qwen's, ▶ qwen3_5.py): the CPU worker keeps the table in its RAM and decodes a
        #   token's row, which the card copies across and un-rotates — where the card's family keeps mapped RAM as a copy
        #   on the card (an OpenCL 1.2 family's), so the table neither takes the card's room nor crosses whole each token.
        if embed_on not in ("auto", "card", "cpu"):
            raise Refused("embed_on is 'auto', 'card' or 'cpu', not %r" % (embed_on,))
        if embed_on == "cpu" and self.P > 1:
            raise Refused("embed_on 'cpu' is one card's: a group's card 0 reads the table in place")
        self.EMBED_CPU = embed_on == "cpu" or (embed_on == "auto" and self.P == 1 and machine.silicon in OPENCL1_FAMILIES)
        # ⭐ THE ROUTED EXPERTS IN RAM, OR A CACHE READ FROM THE DISK (▶ `experts_file`) — the 40 layers' are 272 GB and
        #   node-01 has 251 GB of RAM. `"disk"` (NN-133), as GLM's: every layer's experts a cache in the CPU worker's
        #   own memory, `experts_ram_gb` of it (else what the process may hold, less what it keeps for the rest), an expert
        #   a token picks and the cache does not hold read from the pack straight into a slot (`O_DIRECT`), the least
        #   recently used given up for it (▶ nn's loader)
        if retired_value("experts_from", experts_from):
            raise Refused(retired_value("experts_from", experts_from))
        if experts_from not in ("ram", "disk"):
            raise Refused("experts_from is 'ram' or 'disk', not %r" % (experts_from,))
        self.EXPERTS_FROM = experts_from
        self.EXPERTS_RAM_GB = experts_ram_gb
        self.experts_dir = experts_dir or os.path.join(folder.path, "experts")    # a list: a directory a socket (▶ `sockets`)
        # the experts' files named elsewhere: copies there, the folder kept as it is (▶ `experts_split.settle`)
        self.EXPERTS_ELSEWHERE = experts_dir is not None and (isinstance(experts_dir, (list, tuple)) or os.path.abspath(
            experts_dir) != os.path.abspath(os.path.join(folder.path, "experts")))
        self.SHARES = None                   # the folder's shares where it is split in place (▶ `_settle`)
        self.EXPERTS_LOCK, self.LOCKED_GB = bool(experts_lock), 0.0      # ▶ `_plan`
        self.EXPERTS_REGISTER, self.REGISTERED_GB = experts_register, 0.0  # ▶ `_plan`
        self.REGISTER_REQUIRED = experts_register is True
        # ⭐ THE CARDS' SHARE OF THE ROUTED EXPERTS — ⚖ 2026-10-19: *"each card keeps their half of the expert they are
        #   computing, and at the end we add up the two partials"*. Experts 0 .. card_experts-1 of every layer on the cards,
        #   each card its part of their inner width (the shared expert's cut: whole rotation blocks), the rest in the CPU's
        #   memory: a pick on the cards is a partial on each, added in the group's reduce with the CPU's sum of the others.
        #   ⛳ A FIXED SHARE, NOT A CACHE: the router's bias keeps the experts' load level, so any card_experts of them take
        #   about that share of the picks — and the cards stay in step without deciding anything between them.
        self.NK = int(card_experts)
        if not 0 <= self.NK <= self.EXPERTS:
            raise Refused("card_experts is 0 .. %d, not %d" % (self.EXPERTS, self.NK))
        # ⭐ A TIER A CARD (NN-99): `card_experts_gb` of each card's memory a cache of whole routed experts, promoted from the
        #   CPU's RAM as they are picked (▶ nn's `nn__expert_tier`) — in a group every card a tier of its own, a position's
        #   picks shared out among them and `card_shared` of each card's slots a layer the most picked, kept on every card;
        #   the CPU computes the rest. `card_landing`
        #   ("auto": ▶ `_from_speeds`) and `card_landing_line` as GLM's (▶ `expert_tier.tier`).
        self.CARD_GB = float(card_experts_gb or 0)
        self.CARD_SHARED = None if card_shared in (None, "auto") else float(card_shared)   # "auto": ▶ `_from_speeds`
        self.CARD_SPEEDS, self._FED = None, {}
        self.CARD_LANDING = None if card_landing in (None, "auto") else int(card_landing)
        self.CARD_LANDING_LINE = int(card_landing_line)
        if self.CARD_GB and self.NK:
            raise Refused("card_experts (a fixed share on the cards) or card_experts_gb (a tier a card), not both")
        if self.CARD_GB and self.TOPK > 12:
            raise Refused("a tier takes at most 12 picks a position, not %d" % self.TOPK)
        # ⭐ FROM THE DISK, THE TIER PROMOTED FROM THE CACHE (NN-217, as GLM's and Qwen's, NN-164): the slot a socket's cache
        #   holds an expert in when the promotion is made — a part each over two sockets, stitched as from RAM; the card's
        #   fixed share (`card_experts`) is copied from RAM at the load, and a cache holds none of it then
        if experts_from == "disk" and self.NK:
            raise Refused("a card's fixed share of the experts is copied from the experts in RAM, and from the disk they are a "
                          "cache — experts_from 'ram', or card_experts_gb (a tier promoted from the cache)")
        # ⭐ A SEAT IS ITS OWN STATE, ITS OWN BUFFERS AND ITS OWN VIEW: its slot of every layer's window ring and of every
        #   source's compressed latents (▶ `_plan`, `ring`, `cache`), the buffers alive across a step's end or handed from one
        #   of a step's verbs to the next (▶ SEAT_FIXED),
        #   and the program's names bound to them in the view its steps run in (▶ `_seat_views`). A seat's position is a
        #   chain of steps (▶ `_chain_procedures`): a layer's experts handed to the CPU between two, so the card runs the
        #   other seat's step while the CPU computes. Held only where that is the overlap — every routed expert on the CPU
        #   and one card — and where nothing else is one conversation's: the experts in RAM, no mask, the
        #   embedding on the card
        if self.SEATS > 1:
            why = [w for w, on in (("one card (no cards group)", self.P > 1),
                                   ("every routed expert on the CPU (card_experts 0)", bool(self.NK)),
                                   ("no card tier (card_experts_gb 0)", self.NC == 1 and bool(self.CARD_GB)),
                                   ("the embedding on the card (embed_on 'card')", self.EMBED_CPU),
                                   ("no rank-1 mask", b.mask is not None)) if on]
            if why:
                raise Refused("%s take%s %s" % ("seats above 1" if self.NC == 1 else "a conversation a card", "" if self.NC == 1
                                                else "s", ", ".join(why)))
            if experts_from == "disk":
                raise Refused(experts_file.SEATED_FROM_DISK)
            self.SAMPLES_ON_CARD = False    # the sampler's buffers are one: a seat's token is drawn on the host
            self.BINDINGS = 512 * self.SEATS    # each other seat's buffers, tables and views are names too
        # ⭐ THE ROUTED EXPERTS ON EVERY SOCKET, EACH ITS PART OF EVERY EXPERT IN ITS OWN MEMORY (NN-163, as GLM's): a CPU
        #   worker a NUMA node — x86_avx2's devices 1 and 2, each its threads and its memory on its node — holding its part
        #   of each expert's inner width in whole rotation blocks (of 2304, 1024 and 1280, as the cards' parts of the shared
        #   expert), all six picks run at that width on each, and the parts' sums added on the card. ⭐ A card's tier over them
        #   (NN-167): an inclusive one, each promotion stitched from both sockets' parts — 1,024 and 1,280 inner rows, each
        #   its slot's own plan (nn's PART_SHAPES) — the picks it holds marked for both sockets, which compute the rest.
        #   `MEASURED` (node03,
        #   layers 0-4, measurements/2026-11-07_deepseek_sockets_node03.md): a layer's experts ~1.67 ms on the whole
        #   machine, ~1.05 and ~1.23 ms on the two sockets at once, a token 1.20x sooner. `sockets` None: two where the
        #   machine has two and the placement is theirs — every routed expert in RAM on the CPU, no cards group, a card's
        #   tier inclusive if any, no pipeline `socket` — else one. A conversation a card (`seat_cards`) is theirs: each card hands its
        #   seat's picks to both sockets, as one card's seats do (▶ `_load_seat_cards`).
        #   ⭐ READ FROM THE DISK TOO (NN-148 ③; ⚖ 2026-11-09 *"autotune should take care of it"*): each socket's cache of
        #   its part of every expert, from a file of its own — the folder's `experts/`, the folder split in place (▶
        #   `experts_split.settle`), or `experts_dir` a directory a socket, its own memory's mount. `sockets` 1 in a
        #   config keeps one on a two-socket machine.
        #   ⭐ BESIDE A CARDS GROUP (`tensor_parallel`, NN-306): every card's tier stitched from both sockets' parts as one
        #   card's is — the same sources, the same part shapes — the picks shared out among the cards and marked for both
        #   sockets, card 0 adding the sockets' sum. Named in a config: `sockets` None keeps one socket beside a group.
        held = [w for w, on in (("every routed expert on the CPU (card_experts 0)", bool(self.NK)),
                                ("no pipeline stage a socket (socket None)", socket is not None)) if on]
        if sockets is None:
            sockets = 2 if not held and self.P == 1 and machine is not None and machine.e.devices(machine.cpu) >= 3 else 1
        if not isinstance(sockets, int) or isinstance(sockets, bool) or not 1 <= sockets <= 2:
            raise Refused("sockets is 1 or 2, not %r" % (sockets,))
        if sockets > 1 and held:
            raise Refused("two sockets take %s" % ", ".join(held))
        self.SOCKETS = sockets
        # ⭐ THE ROUTED EXPERTS' ARITHMETIC, ONE FOR THE MACHINE (▶ `experts_file.arithmetic`, NN-272): A — x in int8 with one
        #   scale a vector, a row one int32 (src/docs/design/pending/integer_experts.md §1, §3) — or exact. The CPU computes
        #   experts and a card beside it where it holds some (`card_experts` of them, or its tier, `card_experts_gb`): A where the two are mixed and the card's family answers
        #   A's doors, A on the CPU alone where its family prefers it, exact elsewhere; `experts_int8` true A, false exact.
        #   The experts split over the sockets (`sockets` 2) take it too — ⚖ 2026-12-17 *"ok go with b"*: each socket's
        #   part of a down's input its own scale and its own float step, the parts added; deterministic a config, two
        #   sockets' bits not one socket's. The tables' cell (EXP__INT8): 0 exact, 3 A — the CPU's, and the
        #   card's where the machine's is A and its family answers A's doors.
        a = experts_file.arithmetic(experts_int8, machine, cpu=self.NK < self.EXPERTS,
                                    card=self.NK > 0 or self.CARD_GB > 0) == "a"
        self.CPU_CELL = 3 if a else 0
        self.CARD_CELL = 3 if a and getattr(machine, "silicon", None) in experts_file.A_FAMILIES else 0
        # whether any side's experts compute in integers — the two forms' bound reads it (▶ test/two_forms.py)
        self.EXPERTS_INT8 = self.CPU_CELL != 0 or self.CARD_CELL != 0
        if isinstance(self.experts_dir, (list, tuple)) and (len(self.experts_dir) != sockets or experts_from != "disk"):
            raise Refused("experts_dir names a directory a socket — %d of them — for the experts from the disk over as many "
                          "sockets; this boot reads them from %r over %d" % (len(self.experts_dir), experts_from, sockets))
        each = 512 * ((self.MINTER // 512) // sockets)
        if not each:
            raise Refused("an expert's inner width %d has no whole rotation block for each of %d sockets" % (self.MINTER, sockets))
        self.SPARTS = [(s * each, each if s < sockets - 1 else self.MINTER - s * each) for s in range(sockets)]
        if sockets > 1:
            self.CPUS = [dict(w=self.CPU + s, dev=1 + s, part=s) for s in range(sockets)]
        # a prompt's rows are a card's: one seat's prompt at a time on it (▶ `prefill`)
        self._card_locks = [threading.Lock() for _ in range(self.NC)]
        self._seat_base = 0                      # the first seat of the card a load binds (▶ `_card_buffers`)
        self._plan()
        # ⭐ THE N-GRAM MEMORY'S TABLES IN RAM (`engram_in`, NN-185): "ram" copies them — `engram_from`'s, every layer's rows
        #   and scales — into RAM at the load, and every row a position or a prompt reads is read from there, the disk read
        #   for none (▶ `engram_ds4.Engram.hold`); "cache" reads them through into the system's cache at the load and each
        #   row from the files after; "disk" reads each from the files as it is asked for. "auto": RAM where they fit
        #   beside the experts' memory planned above, the process's own and the system's share — on Windows, the cache
        #   where they fit beside them (▶ `ram_table.place`) — after the experts, so the 203 GB stay on the disk wherever
        #   the experts' RAM leaves them too little. The rows are the files' bytes every way.
        self.ENGRAM_IN = None
        if self.ENG is not None:
            beside = self.cpu_arena + (sum(self.ARENAS) if ram_table.card_in_ram(machine) else 0)
            self.ENGRAM_IN = ram_table.place(self._engram_in, "engram_in", self.ENG.bytes, beside)
            self.TABLE = ("engram_in", self.ENGRAM_IN, self.ENG.bytes, beside,       # what a setup says (▶ autotune)
                          "the n-gram memory's tables")
        # ⭐ A PROMPT AS ROWS (▶ `prefill`): `chunk` positions a step, a layer at a time — each row's attention in order,
        #   the routed experts once over the chunk on the CPU; over a group every card's rows sites taking the group's sum of
        #   the chunk's rows. A card's share of the experts reads a prompt a position at a time
        self.CHUNK = int(chunk) if not self.NK else 0
        if self.CHUNK > 4096:
            raise Refused("chunk is at most 4096 positions, not %d" % self.CHUNK)
        self.HANDB = ((2 * self.H + 2 * self.TOPK + 7) & ~7) + 8 * self.TOPK    # a hand's bytes: ▶ AI_DEEPSEEK_4__HAND
        # `experts_rows`' scratch: the rows' inputs, each pick's pair and weight, its gate-and-up, activation and rotated
        #   rows, and its fp32 sum (▶ nn's `nn__routed__rows`), P the chunk's picks
        P = self.CHUNK * self.TOPK
        self.RSCRATCH = 2 * self.CHUNK * self.H + 18 * P + 8 * P * self.MINTER + 4 * P * self.H + 64
        # the rows verbs' work (▶ the package's `ai_deepseek_4__rows__zzprivate_take`): the pairs, then the attention
        #   site's rows of each step — its input and rotated input, wq_a's and wkv's, the rank normed and rotated, the
        #   query (its answer in place), the answer rotated, the groups' answer, the compressor's latents and gates, the
        #   indexer's queries and weights, the latents normed and their counts, and a block of rows' keys and scores (64 rows
        #   at most: a row `most` keys, its window and its latents) — or the MoE close's: the shared expert's
        #   gate-and-up, activation, rotated, down
        R, QW, ON, I = self.CHUNK, self.QH * self.HD, self.G * self.OR, self.MINTER
        most, block = self.W + (self.TOPK_C if any(self.RATIO) else 0), min(R, 64)
        att = [8 * R * (3 + self.G), 2 * R * self.H, 2 * R * self.H, 2 * R * (self.QR + self.HD), 2 * R * self.QR, 2 * R * self.QR,
               2 * R * QW, 2 * R * QW, 2 * R * ON, 4 * R * self.HD, 2 * R * self.IH * self.ID, 2 * R * self.IH,
               2 * R * self.HD, 4 * (R + 2), block * 2 * most * self.HD, block * 4 * self.QH * most]
        close = [24 * R, 4 * R * I, 2 * R * I, 2 * R * I, 2 * R * self.H]
        self.AWORK = max(sum(att) + 256 * len(att), sum(close) + 256 * len(close), 2 * R * self.H) if R else 0
        self.ERWS = {}                    # each engram layer's rows for a chunk, on every card: (card, layer) -> address
        self.ERWS_OF = {}                 # a conversation a card: each card's ERWS (▶ `_load_seat_cards`)
        self.ISEL_AT = {}                 # each index source's choices, on card 0: a row's `index_topk` and their count
        self.ISCORES_AT, self.CAND_AT = {}, None   # each index source's scores and the candidate blocks' list, on card 0
        # ⭐ A MASK, where the folder's LoRA is one (▶ `nn_rank1_mask_from_projection.py`): `W' = W + Σ r_i·v_iᵀ` beside wo_b
        #   and the shared expert's down, each a site's cells past its table (▶ the package's AI_DEEPSEEK_4__MASK__* and
        #   `_mask_layout`). Chosen at boot.
        self.active_lora = folder.lora if b.mask is not None else None
        self._lora_cache = {}
        self._mask_layout()
        # ⭐ PICTURES ON THE CARD (NN-103): the vision tower's planes in a collection of their own and its scratch in another,
        #   room for a picture of up to `picture_pixels` (0: none, and none of the card's memory for them) — where the pack
        #   carries the tower (`vision.pkl`), this machine holds layer 0 on one card, and a prompt goes as rows (the only
        #   way a picture goes in: its chunks run each layer's router bias for pictures, ▶ `prefill`)
        self.PICTURE_PIXELS = int(picture_pixels or 0)
        whole = json.load(open(os.path.join(folder.path, "config.json")))       # the text model's config is its part
        self.VC, self.IMAGE_TOKEN = whole.get("vision_config"), whole.get("image_token_id")
        self.VIS = bool(self.PICTURE_PIXELS and self.CHUNK and self.P == 1 and 0 in self.run_layers and self.VC
                        and self.IMAGE_TOKEN is not None and os.path.isfile(os.path.join(folder.path, "vision.pkl")))
        if self.VIS and self.SEATS > 1:
            # ⛳ the tower's scratch is one, and its words run as the host's program rather than a seat's step
            raise Refused("a seated boot reads no pictures yet: picture_pixels 0 with seats above 1")
        if self.VIS:
            self._vision_plan()

    def indexer(self, l):
        """The layer whose selection of latents layer `l` attends past `index_topk`: the last index source at or before it."""
        return max(s for s in self.INDEXERS if s <= l)

    def candidate_role(self, l):
        """Layer `l`'s part in the candidate blocks: 1 the candidate source, 2 an index source after it, 0 neither."""
        if self.CAND_FROM < 0 or not self.CAND_REACH or not self.RATIO[l] or l not in self.INDEXERS:
            return 0
        return 1 if l == self.CAND_FROM else 2 if l > self.CAND_FROM else 0

    def source(self, l):
        """The layer whose compressed latents layer `l` reads: the last compressing source at or before it."""
        return max(s for s in self.SOURCES if s <= l)

    @staticmethod
    def sfx(name, s):
        """Card `s`'s own name for a buffer or a table: card 0's is the name itself."""
        return name if s == 0 else "%s_%d" % (name, s)

    def _cut(self, n, s):
        """Card `s`'s part of the matrix `n`: None for whole, ("rows", runs) or ("cols", (first, end))."""
        if self.P == 1:
            return None
        a, QW, GW, i0, ip = "self_attn.", self.QHC * self.HD, self.GC * self.OR, self.I_AT[s], self.I_OF[s]
        sh = "mlp.shared_experts.%s_proj.weight"
        return {a + "wq_b.weight":  ("rows", [(s * QW, QW)]),
                a + "attn_sink":    ("cols", (s * self.QHC, (s + 1) * self.QHC)),
                a + "wo_a.weight":  ("rows", [(s * GW, GW)]),
                a + "wo_b.weight":  ("cols", (s * GW, (s + 1) * GW)),
                sh % "gate":        ("rows", [(i0, ip)]),
                sh % "up":          ("rows", [(i0, ip)]),
                sh % "down":        ("cols", (i0, i0 + ip))}.get(n)

    def _part(self, l, n, s):
        """Card `s`'s bytes of layer `l`'s matrix `n` (data, scales), or None when it holds it whole."""
        c = self._cut(n, s)
        return None if c is None else NL.dense_part(self.b, n, l, **{c[0]: c[1]})

    @staticmethod
    def cn(i, name):
        return ("c_" if i == 0 else "c%d_" % i) + name

    # ── ① the collections ─────────────────────────────────────────────────────────────────────────────────────
    def dense_names(self, l):
        """A layer's matrices that live on the card: all but the routed experts."""
        return [n for n in self.b.names(l) if ".experts." not in n]

    def _plan(self):
        b, run = self.b, self.run_layers
        keys = sorted({n for l in run for n in self.dense_names(l)})
        first = {k: next(l for l in run if k in self.dense_names(l)) for k in keys}
        # each card's plan of each matrix: its part's, or the whole's
        self.PLANS = [{} for _ in range(self.P)]
        for k in keys:
            for s in range(self.P):
                got = self._part(first[k], k, s)
                self.PLANS[s][k] = NL.dense_plan(b, k, first[k]) if got is None else NL.SlotPlan(len(got[0]), 0, 0, len(got[1]))
        # ⭐ ONE COLLECTION A SHAPE, a slot a tensor of it in each layer — the shape on every card, so a type is the same
        #   number on each
        groups = {}
        for k in keys:
            groups.setdefault(tuple((self.PLANS[s][k].up_data, self.PLANS[s][k].down_lut) for s in range(self.P)), []).append(k)
        self.TYPE, self.WHICH, self.WIDTH = {}, {}, {}
        for t, members in enumerate(groups.values()):
            for i, k in enumerate(members):
                self.TYPE[k], self.WHICH[k] = t, i
            self.WIDTH[t] = len(members)
        self.PLAN = self.PLANS[0]
        slots = {t: sum(1 for l in run for n in self.dense_names(l) if self.TYPE[n] == t) for t in self.WIDTH}
        t = len(groups)
        self.T_HEAD, self.T_RING = t, t + 1

        def plan_of(rec):
            data = np.asarray(rec["vbr_data"]).tobytes()
            lut = np.asarray(rec["vbr_lut"]).astype("<f2").tobytes()
            return data, lut, NL.SlotPlan(len(data), 0, 0, len(lut))
        self.head_data, self.head_lut, self.HPLAN = plan_of(self.head_rec)
        self.emb_data, self.emb_lut, _ = plan_of(self.emb_rec)
        self.EMB_ROW_BYTES, self.EMB_BITS = int(self.emb_rec["row_bytes"]), int(self.emb_rec["d"])
        self.EMB_DATA_BYTES, self.HEAD_BITS = len(self.emb_data), int(self.head_rec["d"])
        self.TABLE_BYTES = (len(self.emb_data) + len(self.emb_lut) + 255) // 256 * 256
        # a layer's window: its ring of `W` normed latents, their tails turned, in the up half
        self.RING_BYTES = self.W * self.HD * 2
        self.RPLAN = NL.SlotPlan(self.RING_BYTES, 0, 0, 256)
        # a source layer's compressed latents, a row a group, in the up half; its partial group's ring — the latents,
        # then their gates — in the down half: a collection a ratio, so each source's slot holds its own rows (a ratio-2
        # source half a ratio-1's: 3.355 GB at 1,048,576 positions where one collection took 5.369, `MEASURED`
        # measurements/2026-10-24_nn108_cache_slots_node03.md) — ▶ `cache_plan`
        self.T_CACHE = t + 2
        self.CACHE_ROWS = {l: self.max_context // self.RATIO[l] + 1 for l in run if l in self.SOURCES}
        ratios = sorted({self.RATIO[l] for l in self.CACHE_ROWS}) or [1]
        self.CTYPE, self.CPLANS, self.KEYS = {}, {}, {}
        for i, r in enumerate(ratios):
            rows = self.max_context // r + 1
            self.CTYPE[r] = self.T_CACHE + i
            self.KEYS[r] = rows * self.HD * 2                    # and after the latents, their index keys, a row a latent
            self.CPLANS[r] = NL.SlotPlan(self.KEYS[r] + rows * self.ID * 2, 0, 0, 2 * r * self.HD * 2)
        # the rotary tables — the window's and the compressed latents' (YaRN), a position's cos and sin each — a slot on
        #   every card: as buffers they would size every big one (268 MB each at a million positions)
        self.T_ANG = self.T_CACHE + len(ratios)
        self.ANG_BYTES = self.max_context * self.RD * 4
        self.APLAN = NL.SlotPlan(2 * self.ANG_BYTES, 0, 0, 256)
        # every card's collections — the head card 0's alone, a slot of a few bytes on the others; a layer's ring and a
        #   source's cache a slot a seat (▶ `load`)
        self.COLLECTIONS = [([(t, self.PLANS[s][members[0]], slots[t]) for t, members in enumerate(groups.values())]
                             + [(self.T_HEAD, self.HPLAN if s == 0 else NL.SlotPlan(256, 0, 0, 256), 1),
                                (self.T_RING, self.RPLAN, max(1, len(run)) * self.CARD_SEATS)]
                             + [(self.CTYPE[r], self.CPLANS[r],
                                 max(1, sum(1 for l in self.CACHE_ROWS if self.RATIO[l] == r)) * self.CARD_SEATS)
                                for r in ratios]
                             + [(self.T_ANG, self.APLAN, 1)])
                            for s in range(self.P)]
        self.ARENAS = [sum(p.slot_bytes * n for _, p, n in cs) for cs in self.COLLECTIONS]
        self.collections, self.arena = self.COLLECTIONS[0], self.ARENAS[0]
        # the CPU's one collection: an expert a slot — gate and up rows as one matrix, then down
        r = lambda w: b.record(run[0], EXPERT % (0, w))
        gr, dn = r("gate"), r("down")
        self.EPLAN = NL.SlotPlan(2 * self.MINTER * gr.row_bytes, 2 * self.MINTER * 2, dn.rows * dn.row_bytes, dn.rows * 2)
        self.E_D = gr.d
        # the CPU's slots: a layer copied into RAM leaves out the cards' experts; from the disk none is copied in, and the
        #   slots are the cache's
        ram = run if self.EXPERTS_FROM == "ram" else []
        self.RAM_PER = self.EXPERTS - self.NK                # the CPU's experts of a layer in RAM, past the cards' share
        self.cpu_slots = sum(self.RAM_PER if l in ram else self.EXPERTS for l in run)
        # every expert on the cards leaves the CPU none, and a section's collection of no slot is refused at boot: one,
        #   which nothing reads
        self.cpu_slots = max(1, self.cpu_slots)
        self.SLOTS = None
        if self.EXPERTS_FROM == "disk":
            # ⛳ THE CACHE HOLDS TWO OF A PROMPT'S BATCHES BESIDE WHAT IT KEEPS: nn reads the next batch of a chunk's experts
            #   while one computes (AI_DEEPSEEK_4__EXP__BATCH, 16), and a position's picks stay while they run
            whole = self.EPLAN.slot_bytes * self.cpu_slots
            # n-gram tables the config puts in RAM are held beside the cache, which its default size leaves room for
            budget = experts_file.cache_bytes(whole, self.EXPERTS_RAM_GB,
                                              self.ENG.bytes if self.ENG is not None and self._engram_in == "ram" else 0)
            # ⛳ WITH NO CARD OF ITS OWN, THE DENSE PART IS IN THE SAME RAM — its pool (7.4 GiB at 32,768 positions) and two
            #   gigabytes for its buffers and the pictures' room come out of what the cache may take: `MEASURED` on node03 held to 60 GB, the CPU
            #   alone with the cache at the process's limit less 8 GB was killed for memory in its prompt (62.8 GB
            #   resident, measurements/2026-10-27_nn133_deepseek_disk_node03.md)
            if self.EXPERTS_RAM_GB is None and (self.m.silicon in CPU_FAMILIES + ("host",) or (
                    self.m.silicon in OPENCL1_FAMILIES and not own_memory(self.m))):
                budget -= sum(self.ARENAS) + (2 << 30)
            self.SLOTS = self.cpu_slots = min(self.cpu_slots, max(0, budget) // self.EPLAN.slot_bytes)
            if self.SLOTS < 3 * 16 + self.TOPK:
                raise NoRoom("%d experts is too few for a cache of them — a prompt reads two batches of 16 at once"
                              % self.SLOTS)
        self.cpu_arena = self.EPLAN.slot_bytes * self.cpu_slots
        # each socket's slot of an expert: its part's gate and up rows, their scales, its columns of every down row, every
        #   down row's scale; one socket's the whole expert's, EPLAN
        if any(dn.row_bytes * w % self.MINTER for _, w in self.SPARTS):
            raise Refused("a socket's part of the down rows does not end on a byte")
        self.SPLANS = ([self.EPLAN] if self.SOCKETS == 1 else
                       [NL.SlotPlan(2 * w * gr.row_bytes, 2 * w * 2, dn.rows * (dn.row_bytes * w // self.MINTER), dn.rows * 2)
                        for _, w in self.SPARTS])
        self.CPU_ARENAS = [p.slot_bytes * self.cpu_slots for p in self.SPLANS]
        # `experts_lock`: the layers copied into RAM locked there, so the system cannot swap them out (▶
        #   `experts_file.lock_check`)
        experts_file.lock_check(self.EXPERTS_LOCK, "ram" if ram else self.EXPERTS_FROM,
                                self.EPLAN.slot_bytes * self.RAM_PER * len(ram))
        # `experts_register`: the layers copied into RAM registered with the tiers' cards, a promotion copied straight from
        #   where it lies (▶ `experts_file.register_of`)
        self.EXPERTS_REGISTER = experts_file.register_of(self.EXPERTS_REGISTER, "ram" if ram else self.EXPERTS_FROM,
                                                         self.CARD_GB, self.m.silicon)
        # each card's slot of an expert: its part of the gate and up rows, their scales, its columns of every down row, every
        # down row's scale
        if any(dn.row_bytes * ip % self.MINTER for ip in self.I_OF):
            raise Refused("a card's part of the down rows does not end on a byte")
        self.KPLANS = [NL.SlotPlan(2 * ip * gr.row_bytes, 2 * ip * 2, dn.rows * (dn.row_bytes * ip // self.MINTER), dn.rows * 2)
                       for ip in self.I_OF]
        self.T_CEXP = self.T_ANG + 1
        self.TIER_LEAST = len(run) * self.EPLAN.slot_bytes            # the least tier it takes: a slot a layer
        self.CARD_SLOTS = 0
        if self.CARD_GB:
            # the tier's slots hold whole experts, as the CPU's do: gate and up rows first, then their scales, the down codes
            #   and their scales — the layout nn's tier copies from RAM as it is (▶ `nn__expert_tier__stitch`)
            if self.EPLAN.at_up_data != 0:
                raise Refused("an expert's slot does not start with its gate rows, which a tier copies as they are")
            self.CARD_SLOTS = int(self.CARD_GB * (1 << 30)) // self.EPLAN.slot_bytes
            if self.CARD_SLOTS < len(run):
                raise Refused("%.1f GB holds %d experts, fewer than one a layer" % (self.CARD_GB, self.CARD_SLOTS))
            for k in range(self.P):
                self.COLLECTIONS[k].append((self.T_CEXP, self.EPLAN, self.CARD_SLOTS))
            self.ARENAS = [sum(p.slot_bytes * n for _, p, n in cs) for cs in self.COLLECTIONS]
            self.collections, self.arena = self.COLLECTIONS[0], self.ARENAS[0]
            self.GATE_ROW, self.DOWN_ROW = gr.row_bytes, dn.row_bytes
            # over two sockets too: each part read into its socket's cache, stitched whole on the card (MEASURED node03,
            #   measurements/2026-11-28_deepseek_stream_sockets_node03.md: the rows 5 · 0 over two sockets from RAM and the disk)
            # ⭐ OVER A GROUP OF CARDS TOO (⚖ 2026-11-30 *"ideally we should see this prefill tensor parallelism ported"*):
            #   every card its ring and its slice, its tier streaming the picks the group's tiers share out to it (nn's
            #   RANKS, as GLM's group streams, NN-115 ④), the group's sums added a chunk at a time (▶ `_tp_slice`)
            # ⭐ AND A CONVERSATION A CARD (`seat_cards`, NN-231 — ⚖ 2026-11-30 *"go ahead with 231 for 1.10.1"*): each seat's
            #   card the whole model and its own ring and slice, as one card's — every card's section card 0's (▶
            #   `device_params`), its slots reserved by `_load_seat_cards`; two seats on one card read their prompts a chunk at
            #   a time, their card's room one slice's
            if self.STREAM_ASKED and self.CARD_SEATS == 1:
                # ⭐ THE RING AND THE SLICE (▶ glm5.py's): the ring two of the largest batch of whole experts; the slice one
                #   slot of the slice's rows — their streams, the two sites' mixes, the hands, the rotated inputs, the
                #   routed rows, the n-gram memory's rows and the experts' scratch over them all — held from one layer to
                #   the next. A slot of its own, not the pool's buffers, whose large class takes the largest one's size
                S, H, K = self.SLICE_ROWS, self.H, self.TOPK
                hand, P = ((2 * H + 2 * K + 7) & ~7) + 8 * K, S * K
                parts = [("srows", S * self.MULT * H * 4), ("amix", S * MIX_BYTES), ("bmix", S * MIX_BYTES), ("hands", S * hand),
                         ("xrows", S * H * 2), ("rrows", S * H * 2),
                         ("scratch", 2 * S * H + 18 * P + 8 * P * self.MINTER + 4 * P * H + 64)]
                parts += [("erows%d" % l, S * self.ENG.width * 2) for l in run if self.ENG is not None and l in self.ENGRAM]
                if self.P > 1:                     # a group's: the rows' embeddings, card 0's and the others' zeros, summed
                    parts.append(("erows_e", S * H * 2))
                self.SLICE, at = {}, 0
                for name, size in parts:
                    self.SLICE[name] = (at, size)
                    at = (at + size + 4095) // 4096 * 4096
                self.T_STREAM = max(t for cs in self.COLLECTIONS for t, _, _ in cs) + 1
                self.T_SLICE = self.T_STREAM + 1
                for k in range(self.P):
                    self.COLLECTIONS[k] += [(self.T_STREAM, self.EPLAN, 2 * expert_tier.STREAM_BATCH_MAX),
                                            (self.T_SLICE, NL.SlotPlan(at, 0, 0, 256), 1)]
                self.ARENAS = [sum(p.slot_bytes * n for _, p, n in cs) for cs in self.COLLECTIONS]
                self.collections, self.arena = self.COLLECTIONS[0], self.ARENAS[0]
        # whether the prompt streams as asked — not two seats on one card: autotune offers `stream` only where it does, so
        #   its words say what runs (▶ autotune's `_streams_beside_a_tier`)
        self.STREAM = self.T_STREAM is not None
        if self.NK:
            for k in range(self.P):
                self.COLLECTIONS[k].append((self.T_CEXP, self.KPLANS[k], self.NK * len(run)))
            self.ARENAS = [sum(p.slot_bytes * n for _, p, n in cs) for cs in self.COLLECTIONS]
            self.collections, self.arena = self.COLLECTIONS[0], self.ARENAS[0]

    @staticmethod
    def _section(big, arena, types, kinds, many=128, bigs=3, mains=2, resids=8):
        typed = "".join("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:%d\n"
                        % (t, p.up_bytes, t, p.down_bytes, t, n) for t, p, n in types)
        return ("nn__buffer_resid__size_bytes:2097152\nnn__buffer_resid__qty:%d\n"
                "nn__buffer_main__size_bytes:4194304\nnn__buffer_main__qty:%d\n"
                "nn__buffer_attn_out__size_bytes:1048576\nnn__buffer_attn_out__qty:%d\n"
                "nn__buffer_logits__size_bytes:%d\nnn__buffer_logits__qty:%d\n"
                "nn__buffer_partials__size_bytes:1048576\nnn__buffer_partials__qty:8\n"
                "nn__expert_cache_l1__size_mb:%d\n"
                "nn__cartridge_sink__tokens:1\nnn__cartridge_sink__bytes_per_token_layer:64\n"
                "nn__cartridge_tq4__tokens:1\nnn__cartridge_tq4__bytes_per_token_layer:64\n"
                "nn__cartridge_tq6__tokens:1\nnn__cartridge_tq6__bytes_per_token_layer:64\n"
                "nn__cartridge_fp32__tokens:1\nnn__cartridge_fp32__bytes_per_token_layer:64\n"
                "nn__model__kv_cache_layers_fullattn:%d\nnn__model__kv_cache_layers_deltanet:0\n"
                "nn__conversation__text_size_kb:4\nnn__deltanet_state__bytes_per_layer:64\n"
                "nn__model__layer_types:%s\nnn__expert__types:%d\n%s"
                % (resids, mains, many, big, bigs, (arena + (256 << 20)) >> 20, len(kinds), kinds, len(types), typed))

    def workers(self):
        return [(self.m.silicon, d) for d in self.CARD_DEVS] + [(self.m.cpu, c["dev"]) for c in self.CPUS]

    def _card_census(self, k):
        """The pool buffers card `k`'s load asks for, in bytes (▶ census.py): `_card_buffers` run on a copy of this model,
        given what the load has made by then — its maps of card buffers and seats, and the angles' slot."""
        def run(twin):
            twin.CB, twin.SEAT_AT, twin.ang_at = {}, {}, {k: 0}
            twin._card_buffers(k)
        return census.of(self, run)

    def device_params(self):
        """The card's section and the CPU worker's: {worker: text}."""
        kinds = "f" * self.LAYERS
        big = max(8 << 20, self.VOCAB * 2)
        R = self.CHUNK
        out = {}
        for k in range(self.P):
            ask = self.MASK_ASK.get(k, 0)
            # ⛳ A BUFFER TAKES THE SMALLEST CLASS THAT HOLDS IT, AND AN EXHAUSTED CLASS REFUSES (▶ nn's `getnew`): every
            #   buffer card k's load asks for past 1 MB counted in its own — 2 MB, 4 MB, or a big one — beside what the
            #   classes hold for the rest, counted by running the load's own `_card_buffers` (▶ census.py): a chunk's
            #   rows, every index source's choices and scores, the candidate lists, a seat's own copies of each
            mine = [n for n in self._card_census(k) if n > (1 << 20)]
            large = [n for n in mine if n > (4 << 20)]
            out[k] = self._section(max([big, ask] + large), self.ARENAS[k], self.COLLECTIONS[k], kinds,
                                   many=128 + 32 * (self.CARD_SEATS - 1), bigs=(4 if ask else 3) + len(large),
                                   mains=2 + sum(1 for n in mine if (2 << 20) < n <= (4 << 20)),
                                   resids=8 + sum(1 for n in mine if (1 << 20) < n <= (2 << 20)))
            out[k] += ("nn__ram_buffer_result__size_bytes:64\nnn__ram_buffer_result__qty:1\n"
                       "nn__ram_buffer_experts__size_bytes:64\nnn__ram_buffer_experts__qty:1\n"
                       "nn__ram_buffer_table__size_bytes:%d\nnn__ram_buffer_table__qty:1\n"
                       % (self.TABLE_BYTES if k == 0 and not self.EMBED_CPU else 256))
        for k in range(1, self.NC):                     # a conversation a card: every card the whole model, as card 0
            out[k] = out[0]
        # the CPU's: each card past the first its own hand-off too (▶ `_load_seat_cards`) — a prompt's hands, routed rows and
        #   scratch, and the small buffers
        more = self.NC - 1
        for c in self.CPUS:
            out[c["w"]] = self._section(max(1 << 20, R * self.HANDB, R * self.H * 2, self.RSCRATCH if R else 0),
                                        self.CPU_ARENAS[c["part"]], [(0, self.SPLANS[c["part"]], self.cpu_slots)], kinds,
                                        many=16 + 4 * (self.CARD_SEATS - 1) + 8 * more,
                                        bigs=3 + (3 if R else 0) + (more if R else 0), resids=8 + (2 * more if R else 0))
            if self.EMBED_CPU and c["part"] == 0:      # the embedding's table, the CPU worker's (▶ `__init__`)
                out[c["w"]] += ("nn__ram_buffer_result__size_bytes:64\nnn__ram_buffer_result__qty:1\n"
                                "nn__ram_buffer_experts__size_bytes:64\nnn__ram_buffer_experts__qty:1\n"
                                "nn__ram_buffer_table__size_bytes:%d\nnn__ram_buffer_table__qty:1\n" % self.TABLE_BYTES)
        return out

    # ── ② the load ───────────────────────────────────────────────────────────────────────────────────────────
    def _settle(self):
        """The folder as this boot reads its experts (▶ `experts_split.settle`): split over two sockets, or whole for one —
        moved a layer at a time where it is not — and held for as long as the machine runs."""
        from . import experts_split
        self.SHARES, fd = experts_split.settle(self.folder, self.SOCKETS, list(self.run_layers),
                                               elsewhere=self.EXPERTS_ELSEWHERE)
        if fd is not None:
            self.m.held_files.append(fd)

    def load(self, progress=None):
        self._settle()
        if self.NC > 1:
            return self._load_seat_cards(progress)
        m, b = self.m, self.b
        if self.P > 1:                                # the cards' group first: refused before a weight is read
            m.join_group(self.GROUP, self.P)
        self._hold_engram(progress)
        self.ring_at, self.cache_at, self.ang_at, self.CB, self.MASK_CELLS = {}, {}, {}, {}, {}
        # seat -> (card, layer) -> its slot of the layer's ring, and of a source's cache; seat 0's are ring_at and cache_at
        self.ring_seats, self.cache_seats = {s: {} for s in range(self.SEATS)}, {s: {} for s in range(self.SEATS)}
        self.SEAT_AT = {}                 # (buffer, seat) -> its address, a seat's own buffers (▶ `_card_buffers`)
        for k in range(self.P):
            m.act_as(k)
            loader = m.loader()
            if k == 0:
                loader.layer_width(0, self.T_HEAD, 1)
                self.HEAD_AT = loader.load_bytes(self.HPLAN, self.T_HEAD, 0, self.head_data, self.head_lut)
                if self.EMBED_CPU:                      # the CPU worker's own (▶ `__init__`)
                    m.act_as(self.CPU)
                table = "c_embedding" if self.EMBED_CPU else "EMBEDDING"
                self.EMB_AT = m.buffer(self.TABLE_BYTES, table + "_planes", ram=True)
                m.write(self.EMB_AT, self.emb_data)
                m.write(self.EMB_AT + self.EMB_DATA_BYTES, self.emb_lut)
                # the table as the matrix a program reads a row of: its codes, then one scale a row
                m.matrix_turboquant(table, table + "_planes", self.EMB_DATA_BYTES // 2, self.EMB_DATA_BYTES // 2, self.VOCAB, self.H, self.EMB_BITS)
                if self.EMBED_CPU:
                    m.act_as(k)
            for l in self.run_layers:
                for t in sorted({self.TYPE[n] for n in self.dense_names(l)}):
                    loader.layer_width(l, t, self.WIDTH[t])
                for n in self.dense_names(l):
                    got = self._part(l, n, k)
                    if got is None:
                        loader.load_dense(b, self.PLANS[k][n], self.TYPE[n], n, l, which=self.WHICH[n])
                    else:
                        loader.load_bytes(self.PLANS[k][n], self.TYPE[n], l, got[0], got[1], which=self.WHICH[n])
                # seat s's ring its layer's slot s, and its cache its source's: the plane's expert is the seat
                loader.layer_width(l, self.T_RING, self.CARD_SEATS)
                for seat in range(self.CARD_SEATS):
                    at = loader.reserve(self.T_RING)
                    loader.assign(l, self.T_RING, seat, at)
                    self.ring_seats[seat][(k, l)] = at
                self.ring_at[(k, l)] = self.ring_seats[0][(k, l)]
                if l in self.CACHE_ROWS:
                    ct = self.cache_plan(l)[0]
                    loader.layer_width(l, ct, self.CARD_SEATS)
                    for seat in range(self.CARD_SEATS):
                        at = loader.reserve(ct)
                        loader.assign(l, ct, seat, at)
                        self.cache_seats[seat][(k, l)] = at
                    self.cache_at[(k, l)] = self.cache_seats[0][(k, l)]
            l0 = self.run_layers[0]
            loader.layer_width(l0, self.T_ANG, 1)
            self.ang_at[k] = loader.reserve(self.T_ANG)
            loader.write(self.ang_at[k], angles(self.max_context, self.RD, self.THETA).tobytes()
                         + angles(self.max_context, self.RD, **self.YARN).tobytes())
            loader.assign(l0, self.T_ANG, 0, self.ang_at[k])
            if self.NK:
                self._load_card_experts(k, loader)
            if self.CARD_GB:
                for l in self.run_layers:
                    loader.layer_width(l, self.T_CEXP, self.EXPERTS)
                    if self.T_STREAM is not None:       # ...and the ring's, which every layer streams through
                        loader.layer_width(l, self.T_STREAM, self.EXPERTS)
            if self.T_SLICE is not None:                # the slice a prompt is read layer-major in, its one slot a card
                loader.layer_width(0, self.T_SLICE, 1)
                self.SLICE_ATS[k] = loader.reserve(self.T_SLICE)
                loader.assign(0, self.T_SLICE, 0, self.SLICE_ATS[k])
                self.SLICE_AT = self.SLICE_ATS[0]
            if k == 0 and self.VIS:
                self._vision_load(loader)
            if loader.handed() != 0:
                raise Refused("card %d: %d slots were reserved and never published" % (k, loader.handed()))
            self._card_buffers(k)
            self._mask_buffers(k)
        self.head_data = self.head_lut = self.emb_data = self.emb_lut = None
        self._load_experts(progress)
        for c in self.CPUS:
            m.act_as(c["w"])
            self._cpu_buffers(c["part"])
        m.act_as(self.CPU)
        m.bind_values(dict(VOCAB=self.VOCAB, STOPS=STOPS_MOST, SEEN=sampling.SEEN, GROUP=self.GROUP))
        for k in range(self.P):
            m.act_as(k)
            self._tables(k)
            if self.T_SLICE is not None and self.P > 1:   # a group's card: its slice's parts by its own names, bound as
                m.bind_values({self.sfx("slice_" + name, k): self._slice_plane(name) for name in self.SLICE})   # that card
        if self.VIS:
            m.act_as(CARD)
            self._vision_tables()
        if self.CARD_GB:
            m.act_as(CARD)
            expert_tier.bind(m, {k: self.sfx("tier_card", k) for k in range(self.P)}, len(self.workers()))
        if self.P > 1:
            # ⭐ THE GROUP: each card joins it on its own worker, card 0 first (▶ `Machine.join_group`)
            m.node_array("TP_POS", 1)
            if self.CHUNK:
                m.node_array("TP_ROWS", 2)          # a chunk's first position and its rows (▶ `_tp_rows`)
            if self.T_SLICE is not None:
                m.node_array("TP_SLICE", 4)         # a slice's first position, its chunks, its last chunk's rows, a chunk's
            m.join_group(self.GROUP, self.P)
        m.act_as(CARD)
        m.define_programs(self._procedures)
        if self.SEATS > 1:
            self._seat_views(0)
        if self.CARD_GB and ((self.P > 1 and self.CARD_SHARED is None) or self.CARD_LANDING is None):
            self._from_speeds()
        self.global_ = None
        self.b.release()                            # every layer's file let go (▶ `Bundle.release`)
        self._warm_engram(progress)

    def _hold_engram(self, progress):
        """The n-gram memory's tables copied into RAM where `engram_in` has them there (▶ `engram_ds4.Engram.hold`)."""
        if self.ENGRAM_IN == "ram":
            self.ENG.hold(progress)

    def _warm_engram(self, progress):
        """The n-gram memory's tables read into the system's file cache where `engram_in` has them there
        (▶ `engram_ds4.Engram.warm`), the load's last step, once the layers' files are let go (▶ qwen4_exp's `load`)."""
        if self.ENGRAM_IN == "cache":
            self.ENG.warm(progress)

    def _load_seat_cards(self, progress=None):
        """⭐ A CONVERSATION A CARD (`seat_cards`): each card, the last first, its head and embedding, its whole dense model,
        its seat's rings and caches and its angles into its own collections, its buffers and tables, and the CPU worker's
        hand-off for it — its copies of the hand and the rows, its routed sums, its scratch and its experts tables, so
        two cards' prompts never share a routed row — all bound under the program's names, its SEAT_CARD among them; the
        programs defined over the first card loaded, each card's views frozen over its own (▶ `_seat_views`). Card 0's
        come last, so the bindings as they stand are card 0's. The routed experts once, into the CPU worker's memory,
        after every card."""
        m, b = self.m, self.b
        self._hold_engram(progress)
        self.ring_at, self.cache_at, self.ang_at, self.CB, self.MASK_CELLS = {}, {}, {}, {}, {}
        self.ring_seats, self.cache_seats = {s: {} for s in range(self.SEATS)}, {s: {} for s in range(self.SEATS)}
        self.SEAT_AT, self.ERWS_OF = {}, {}
        # ⭐ A TIER A CARD (NN-167, as GLM's NN-166): each card's tier copies from the experts in RAM — its sources their
        #   slots — so with one they are loaded first, and each card's tier made with its tables, bound to that card alone
        #   and frozen in its views
        if self.CARD_GB:
            self._load_experts(progress)
        for card in reversed(range(self.NC)):
            m.act_as(card)
            self._seat_base = seat = card * self.CARD_SEATS
            loader = m.loader()
            loader.layer_width(0, self.T_HEAD, 1)
            self.HEAD_AT = loader.load_bytes(self.HPLAN, self.T_HEAD, 0, self.head_data, self.head_lut)
            table = "EMBEDDING"
            self.EMB_AT = m.buffer(self.TABLE_BYTES, table + "_planes", ram=True)
            m.write(self.EMB_AT, self.emb_data)
            m.write(self.EMB_AT + self.EMB_DATA_BYTES, self.emb_lut)
            # the table as the matrix a program reads a row of: its codes, then one scale a row
            m.matrix_turboquant(table, table + "_planes", self.EMB_DATA_BYTES // 2, self.EMB_DATA_BYTES // 2, self.VOCAB, self.H, self.EMB_BITS)
            for l in self.run_layers:
                for t in sorted({self.TYPE[n] for n in self.dense_names(l)}):
                    loader.layer_width(l, t, self.WIDTH[t])
                for n in self.dense_names(l):
                    loader.load_dense(b, self.PLANS[0][n], self.TYPE[n], n, l, which=self.WHICH[n])
                # the card's seat's ring its layer's slot, and its cache its source's — the seat's own, as a card's
                loader.layer_width(l, self.T_RING, 1)
                self.ring_seats[seat][(0, l)] = at = loader.reserve(self.T_RING)
                loader.assign(l, self.T_RING, 0, at)
                if l in self.CACHE_ROWS:
                    ct = self.cache_plan(l)[0]
                    loader.layer_width(l, ct, 1)
                    self.cache_seats[seat][(0, l)] = at = loader.reserve(ct)
                    loader.assign(l, ct, 0, at)
            if self.CARD_GB:                        # the card's tier: its band of every layer
                for l in self.run_layers:
                    loader.layer_width(l, self.T_CEXP, self.EXPERTS)
                    if self.T_STREAM is not None:   # ...and its ring's, which a slice's layer streams through
                        loader.layer_width(l, self.T_STREAM, self.EXPERTS)
            if self.T_SLICE is not None:            # the slice its conversation's prompt is read layer-major in
                loader.layer_width(0, self.T_SLICE, 1)
                self.SLICE_ATS[card] = loader.reserve(self.T_SLICE)
                loader.assign(0, self.T_SLICE, 0, self.SLICE_ATS[card])
            l0 = self.run_layers[0]
            loader.layer_width(l0, self.T_ANG, 1)
            self.ang_at[0] = loader.reserve(self.T_ANG)
            loader.write(self.ang_at[0], angles(self.max_context, self.RD, self.THETA).tobytes()
                         + angles(self.max_context, self.RD, **self.YARN).tobytes())
            loader.assign(l0, self.T_ANG, 0, self.ang_at[0])
            if loader.handed() != 0:
                raise Refused("card %d: %d slots were reserved and never published" % (card, loader.handed()))
            self._card_buffers(0)                   # under the program's names: card 0's, as each card is a whole model
            self.ERWS_OF[card] = {(card, l): at for (_, l), at in self.ERWS.items()}
            for c in self.CPUS:                     # the card's hand-off on the CPU: on each socket its part's
                m.act_as(c["w"])
                self._cpu_buffers(c["part"])
            m.act_as(self.CPU)
            m.bind_values(dict(VOCAB=self.VOCAB, STOPS=STOPS_MOST, SEEN=sampling.SEEN, GROUP=self.GROUP, SEAT_CARD=card))
            m.act_as(card)
            self._seat_card = card
            self._tables(0)                         # its sites over its own planes and buffers, and its CPU tables
            m.act_as(card)
            if self.CARD_GB:                        # its tier bound to it alone
                expert_tier.bind(m, {card: "tier_card"}, len(self.workers()))
            if card == self.NC - 1:
                m.define_programs(self._procedures)
                m.act_as(card)
            if self.CARD_GB and self.CARD_LANDING is None:
                # a visit's landings timed once — on the first card loaded, its head the card's reading, so after the
                #   programs — and taken by the rest; its tier made again with them before its views are frozen
                self._from_speeds()
                m.act_as(card)
            self._seat_views(card)
        self.ring_at, self.cache_at = dict(self.ring_seats[0]), dict(self.cache_seats[0])
        self.SLICE_AT = self.SLICE_ATS.get(0)
        self.head_data = self.head_lut = self.emb_data = self.emb_lut = None
        if not self.CARD_GB:
            self._load_experts(progress)
        self._seat_base = 0
        m.act_as(CARD)
        self.global_ = None
        self.b.release()                            # every layer's file let go (▶ `Bundle.release`)
        self._warm_engram(progress)

    def _card_pieces(self, view, l, x, k):
        """Card `k`'s part of expert `x` of layer `l` as its slot's pieces: rows I_AT[k] .. + I_OF[k] of gate and up and
        their scales, the same columns of every down row, every down row's scale."""
        g, u, d = (self.b.record(l, EXPERT % (x, w)) for w in ("gate", "up", "down"))
        i0, ip, p = self.I_AT[k], self.I_OF[k], self.KPLANS[k]
        span = lambda at, n: view[at:at + n]
        b0, rb = d.row_bytes * i0 // self.MINTER, d.row_bytes * ip // self.MINTER
        d_at = d.data_span()[0]
        cols = np.ascontiguousarray(view[d_at:d_at + d.rows * d.row_bytes].reshape(d.rows, d.row_bytes)[:, b0:b0 + rb]).reshape(-1)
        return [(p.at_up_data, span(g.data_span()[0] + i0 * g.row_bytes, ip * g.row_bytes)),
                (p.at_up_data + ip * g.row_bytes, span(u.data_span()[0] + i0 * u.row_bytes, ip * u.row_bytes)),
                (p.at_up_lut, span(g.lut_span()[0] + i0 * 2, ip * 2)),
                (p.at_up_lut + ip * 2, span(u.lut_span()[0] + i0 * 2, ip * 2)),
                (p.at_down_data, cols), (p.at_down_lut, span(*d.lut_span()))]

    def _load_card_experts(self, k, loader):
        """Card `k`'s parts of experts 0 .. NK-1 of every layer, into its collection of them."""
        for l in self.run_layers:
            view = np.frombuffer(self.b.blob(l), dtype=np.uint8)
            loader.layer_width(l, self.T_CEXP, self.EXPERTS)
            for x in range(self.NK):
                at = loader.reserve(self.T_CEXP)
                for into, piece in self._card_pieces(view, l, x, k):
                    loader.write(at + into, piece.tobytes())
                loader.assign(l, self.T_CEXP, x, at)

    def _expert_pieces(self, view, l, x, part):
        """Expert `x` of layer `l` as its slot's pieces (▶ `experts_file`)."""
        g, u, d = (self.b.record(l, EXPERT % (x, w)) for w in ("gate", "up", "down"))
        first, width = self.SPARTS[part]
        return expert_tier.part_pieces_at(view, g, u, d, self.SPLANS[part], first, width, self.MINTER)

    def _load_socket_experts(self, progress):
        """Every layer's routed experts into each socket's slots, its part of every expert, copied in from the mapped
        bundle — a layer at a time for every socket, so a layer's file is read once (▶ GLM's `_load_experts`)."""
        m, b = self.m, self.b
        loaders = {}
        for c in self.CPUS:
            m.act_as(c["w"])
            loaders[c["w"]] = m.loader()
        held = {c["w"]: [] for c in self.CPUS}
        src = {}                            # (layer, socket) -> its part of every expert, where a tier copies it from
        # the folder split in place: each socket's slot as its share holds it (▶ `experts_split.Shares`)
        sh = self.SHARES
        moved = sh.moved if sh is not None else set()
        for i, l in enumerate(self.run_layers):
            pieces = (lambda view, l, x, s: [(0, sh.slot(s, l, x))]) if l in moved else self._expert_pieces
            view = np.frombuffer(b.blob(l), dtype=np.uint8) if l not in moved else None
            for c in self.CPUS:
                m.act_as(c["w"])
                loader = loaders[c["w"]]
                loader.layer_width(l, 0, self.EXPERTS)
                for x in range(self.EXPERTS):
                    at = loader.reserve(0)
                    for into, piece in pieces(view, l, x, c["part"]):
                        m.write_from(at + into, piece.ctypes.data, piece.nbytes)
                    loader.assign(l, 0, x, at)
                    held[c["w"]].append(at)
                    src.setdefault((l, c["part"]), []).append(at)
            view = piece = None                   # a slice left bound keeps the map open: `release` refuses it
            if l not in moved:
                b.release(l)
            if progress:
                progress(i + 1, len(self.run_layers), "experts")
        for c in self.CPUS:
            m.act_as(c["w"])
            if loaders[c["w"]].handed() != 0:
                raise Refused("%d expert slots were reserved and never published" % loaders[c["w"]].handed())
        self.SRC = src
        self.LOCKED_GB = sum(experts_file.lock_experts(self.EXPERTS_LOCK, held[c["w"]], self.SPLANS[c["part"]].slot_bytes)
                             for c in self.CPUS)
        self.REGISTERED_GB = sum(experts_file.register_experts(m, self.EXPERTS_REGISTER, range(max(self.P, self.NC)), held[c["w"]],
                                                               self.SPLANS[c["part"]].slot_bytes, self.REGISTER_REQUIRED)
                                 for c in self.CPUS)
        m.act_as(CARD)

    def _load_experts(self, progress):
        """Every layer's routed experts into the CPU worker's slots, copied in from the mapped bundle; from the disk, none,
        the slots a cache."""
        m, b, p = self.m, self.b, self.EPLAN
        if self.EXPERTS_FROM == "disk":
            self.SRC = {}
            self._cache_experts(progress)
            return
        if self.SOCKETS > 1:
            self._load_socket_experts(progress)
            return
        m.act_as(self.CPU)
        loader, at = m.loader(), {}
        self.SRC = {}                     # every layer's experts' addresses in RAM, which a tier copies from
        for i, l in enumerate(self.run_layers):
            view = np.frombuffer(b.blob(l), dtype=np.uint8)
            loader.layer_width(l, 0, self.EXPERTS)
            # ⛳ nn NUMBERS A WORKER'S EXPERTS FROM ITS `first`: the CPU's, past the cards' NK, are expert x at x - NK
            for x in range(self.NK, self.EXPERTS):
                at[(l, x)] = loader.reserve(0)
                for into, piece in self._expert_pieces(view, l, x, 0):
                    m.write_from(at[(l, x)] + into, piece.ctypes.data, piece.nbytes)
                loader.assign(l, 0, x - self.NK, at[(l, x)])
            self.SRC[l] = [at.get((l, x), 0) for x in range(self.EXPERTS)] if not self.NK else None
            # the layer's file let go once its experts are copied out — the loop's last slice of its map with it — so its
            #   pages do not sit beside the experts in RAM until the load ends (▶ `Bundle.release`)
            view = piece = None
            b.release(l)
            if progress:
                progress(i + 1, len(self.run_layers), "experts")
        if loader.handed() != 0:
            raise Refused("%d expert slots were reserved and never published" % loader.handed())
        held = [at[(l, x)] for l in self.run_layers for x in range(self.NK, self.EXPERTS)]
        self.LOCKED_GB = experts_file.lock_experts(self.EXPERTS_LOCK, held, p.slot_bytes)
        self.REGISTERED_GB = experts_file.register_experts(m, self.EXPERTS_REGISTER, range(max(self.P, self.NC)), held, p.slot_bytes,
                                                           self.REGISTER_REQUIRED)
        m.act_as(CARD)

    def _cache_experts(self, progress):
        """Every layer's routed experts as a cache in the CPU worker's memory, read from the pack where they lie (▶
        `experts_file.cache_experts`): the backing tables the experts tables name, {(worker, layer): name}."""
        self.BACKING = experts_file.cache_experts(self.m, self.b, [(c["w"], c["part"], self.SOCKETS) for c in self.CPUS],
                                                  self.SPLANS, self.run_layers, self.EXPERTS, self.experts_dir,
                                                  self._expert_pieces, list(range(self.LAYERS)), progress=progress,
                                                  shares=None if self.EXPERTS_ELSEWHERE else self.SHARES)
        self.m.act_as(CARD)

    def _backing(self, l, w=None):
        """A CPU's experts table's last cell where the experts are a cache: worker `w`'s backing of layer `l` (the CPU's,
        or a socket's)."""
        return [self.BACKING[(self.CPU if w is None else w, l)]] if self.SLOTS is not None else []

    def _card_buffers(self, k):
        """Card `k`'s buffers, by its own names (▶ `sfx`): card 0's are the names themselves, and only card 0 has the head's,
        the sampler's and the answer's."""
        m, H, n = self.m, self.H, lambda name: self.sfx(name, k)
        signs = 1.0 - 2.0 * np.unpackbits(np.frombuffer(self.global_["__signs__"]["plane"], dtype=np.uint8),
                                          bitorder="little").astype(np.float64)
        self.signs = signs
        final_w = np.frombuffer(np.asarray(self.global_["model.language_model.norm.weight"]["vbr_data"]).tobytes(),
                                dtype="<f2").astype(np.float64)[:H]
        cb = self.CB[k] = {}

        def own(nbytes, name, datatype=None):
            """Card k's buffer `name` and each other seat's beside it (▶ SEAT_FIXED): seat 0's address. `datatype`: a vector
            of its elements ('fp16', 'tqfp16' or 'fp32')."""
            width = 4 if datatype == "fp32" else 2
            make = (lambda nm: m.vector(nbytes // width, datatype, nm)) if datatype else (lambda nm: m.buffer(nbytes, nm))
            got = [make(self.seat_name(n(name), seat)) for seat in range(self.CARD_SEATS)]
            if k == 0:
                self.SEAT_AT.update(((name, self._seat_base + seat), at) for seat, at in enumerate(got))
            return got[0]
        m.buffer(1024, n("signs"), _half(signs[:512]))
        m.buffer(1024, n("ones512"), _half(np.ones(512)))
        if k == 0:
            m.vector(512, "fp16", "nn__rotation__signs", _half(signs[:512]))   # what nn's tqfp16 conversions read (▶ nn's init.lisp)
        m.vector(H, "fp16", n("signs_row"), _half(np.tile(signs[:512], H // 512)))
        m.vector(H, "fp16", n("fnw"), _half(final_w))
        m.vector(H, "fp16", n("zero_h"), _half(np.zeros(H)))
        cb["streams"] = own(self.MULT * H * 4, "streams")
        # ⛔ A SEAT'S OWN, AND NOT FOR SURVIVING A STEP'S END: the embedding's `u` `hu` `e` and the head's `hm` `hn` `hnr` are
        #   each handed from one verb to the next inside a step, so another seat's step run between two of them — a slice
        #   giving the card's worker up mid-step — would write them (NN-159, `MEASURED`: at a slice of 1 µs, one card's
        #   copy of them, seat 1 answered another's tokens)
        # u the embedding's row decoded and still turned (tqfp16): nn's conversion into fp16 would turn it back too, and the
        #   program turns it back itself (▶ `_procedures`)
        for nm in ("u", "hu", "e", "hn", "hnr"):
            cb[nm] = own(H * 2, nm, "tqfp16" if nm == "u" else "fp16")
        cb["routed"] = own(H * 2, "routed", "fp16")
        for s in range(1, self.SOCKETS):              # every other socket's share of the routed sum, then added (NN-163)
            own(H * 2, "routed%d" % s, "fp16")
        cb["hm"] = own(H * 4, "hm", "fp32")             # the head's collapse, floats like the streams
        # the two sites' mixes, handed from one site to the next, and the first layer's one-hot `pre`
        cb["mixa"] = own(MIX_BYTES, "mixa")
        cb["mixb"] = own(MIX_BYTES, "mixb")
        # what the first layer this machine runs collapses by: the model's one-hot `pre` at layer 0, or — a later stage of a
        # pipeline — the mix the stage before it handed on with the streams (▶ `forward`)
        first = np.zeros(MIX_BYTES // 4, dtype="<f4")
        first[0] = 1.0
        cb["mix_in"] = m.buffer(MIX_BYTES, n("mix_in"), first.tobytes())
        if self.P > 1:
            # the group's sums land here, and nothing else writes it (▶ ai_deepseek_4's `zzprivate_tp`); every card past the
            # first takes a position's embedding as the group's sum of its zeros and card 0's (`_procedures`)
            cb["tsum"] = m.vector(H, "fp16", n("tsum"))
        if k == 0:
            m.buffer(64, "weights")
            own(64, "res")                              # the head's argmax, read back by the next verb: a seat's own
            sampling.buffers(m)
            self._answer_buffers()
            self.LOGITS_AT = own(self.VOCAB * 2, "logits_h", "fp16")
        if any(self.RATIO[l] for l in self.run_layers):
            m.buffer((self.W + self.TOPK_C) * self.HD * 2, n("gather"))
            m.buffer(2 * 64 * self.HD, n("czero"), _half(np.zeros(64 * self.HD)))
            for l in self.run_layers:
                if l in self.INDEXERS:
                    # its scores, a float a latent of its source's cache: an index source's own, so a check reads each
                    at = m.buffer(4 * (self.CACHE_ROWS[self.source(l)] + 1), n("iscores%d" % l))
                    if k == 0:
                        self.ISCORES_AT[l] = at
                    # a choice a row: a chunk's rows each keep theirs (▶ the package's A PROMPT AS ROWS) — a seat's own, as
                    #   the layers after the index source read it (the scores the source's verb alone reads)
                    at = own(4 * (self.TOPK_C + 1) * max(1, self.CHUNK), "isel%d" % l)
                    if k == 0:
                        self.ISEL_AT[l] = at
            if any(self.candidate_role(l) for l in self.run_layers):
                # the candidate blocks: a list a row, the source's and read by the index sources after it — a seat's own —
                #   and a scratch for the source's block scores or a later source's scores of its candidates and its
                #   choice among them, which its verb alone reads
                at = own(4 * (self.CAND_REACH + 1) * max(1, self.CHUNK), "cand")
                if k == 0:
                    self.CAND_AT = at
                m.buffer(max(4 * (max(self.CACHE_ROWS.values()) // self.CAND_BLOCK + 1), 4 * self.CAND_REACH + 4 * (self.TOPK_C + 1)),
                         n("cscratch"))
        m.buffer(self.QH * (self.W + self.TOPK_C) * 4, n("scores"))
        QW, ON, I = self.QH * self.HD, self.G * self.OR, self.MINTER
        m.buffer(2 * (5 * H + 3 * self.QR + self.HD + 3 * QW + 2 * ON + 4 * self.HD + self.ID + self.IH * self.ID + self.IH) + 256,
                 n("ascratch"))
        # the MoE site's scratch: its first `hidden` halves the shared expert's answer, kept from `shared` to `close` —
        #   across a seat's step's end (▶ `_chain_procedures`), so a seat's own
        own(2 * (4 * H + self.EXPERTS) + 8 * I + 256, "mscratch")
        cb["hand"] = own(2 * (H + self.TOPK), "hand")
        if k == 0 and self.EMBED_CPU:
            m.node_array("EMB_TOK", 1)              # the token the CPU worker decodes the row of (▶ `_procedures`)
        if k == 0 and self.CHUNK:
            # a chunk's rows: their streams and the two sites' mixes, the hands the CPU reads, what its experts give back,
            #   the n-gram memory's rows and the tokens
            R = self.CHUNK
            self.SROWS_AT = m.buffer(R * self.MULT * H * 4, "srows")
            m.buffer(R * MIX_BYTES, "amix")
            m.buffer(R * MIX_BYTES, "bmix")
            m.buffer(R * self.HANDB, "hands")
            m.buffer(R * H * 2, "rrows")
            for s in range(1, self.SOCKETS):          # every other socket's share of a chunk's routed rows
                m.buffer(R * H * 2, "rrows%d" % s)
            m.buffer(R * H * 2, "xrows")
            m.buffer(self.AWORK, "awork")
            m.node_array("TOKS", max(R, self.SLICE_ROWS if self.T_SLICE is not None else 0))
            m.node_array("ROWS_N", 1)
        if self.CHUNK and self.P > 1:
            # a group's chunk on every card: the sums of its rows (▶ ai_deepseek_4's `..._rows__zzprivate_sum`) and the rows'
            #   embedding — card 0's, the group's sum of its own and the others' zeros; every other card its rows as card 0's
            R = self.CHUNK
            m.buffer(R * H * 2, n("tsums"))
            m.buffer(R * H * 2, n("erows_e"))
            if k > 0:
                m.buffer(R * H * 2, n("zerows"), _half(np.zeros(R * H)))
                m.buffer(R * self.MULT * H * 4, n("srows"))
                m.buffer(R * MIX_BYTES, n("amix"))
                m.buffer(R * MIX_BYTES, n("bmix"))
                m.buffer(R * self.HANDB, n("hands"))
                m.buffer(R * H * 2, n("xrows"))
                m.buffer(R * H * 2, n("zrows"), _half(np.zeros(R * H)))
                m.buffer(self.AWORK, n("awork"))
        if self.NK or self.CARD_GB:
            m.buffer(8 * self.TOPK * self.MINTER, n("kscratch"))
            cb["routed_k"] = m.vector(H, "fp16", n("routed_k"))
        for seat in range(self.CARD_SEATS):
            m.node_array(self.seat_name(n("picks"), seat), self.TOPK)
            if self.SEATS > 1:          # a seat's chain carries its position and how it ends (▶ `_chain_procedures`)
                m.node_array(self.seat_name("HERE", seat), 2)
        if self.ENG is not None:
            cb["eng"] = {}
            for l in self.run_layers:
                if l in self.ENGRAM:
                    cb["eng"][l] = own(self.ENG.width * 2, "eng%d" % l, "fp16")     # written by the host before a seat's position
                    rec = lambda name: self.b.record(l, name)
                    import nn_unpack_model as NU
                    q, kk = (np.asarray(NU.decode_record(rec(x).rec, self.b.blob(l)), dtype=np.float64)
                             for x in ("engram.q_weight", "engram.k_weight"))
                    m.buffer(self.MULT * H * 2, n("engw%d" % l), _half(q * kk))
                    if self.CHUNK:
                        self.ERWS[(k, l)] = m.buffer(self.CHUNK * self.ENG.width * 2, n("erows%d" % l))
            m.buffer(2 * (self.ENG.width + (self.MULT + 1) * H) + 256, n("escratch"))
        if k == 0:
            # card 0's, by the names the rest of this runtime reads them by
            self.at = {nm: cb[nm] for nm in ("u", "hu", "e", "hm", "hn", "hnr", "routed", "hand")}
            self.STREAMS_AT, self.MIXA_AT, self.MIXB_AT, self.MIXIN_AT = cb["streams"], cb["mixa"], cb["mixb"], cb["mix_in"]
            self.ANGLES_AT = self.ang_at[0]
            self.ENG_AT = cb.get("eng", {})

    def _cpu_buffers(self, i):
        m, H, c = self.m, self.H, lambda name: self.cn(i, name)
        m.buffer(1024, c("signs"), _half(self.signs[:512]))
        for nm in ("e",) + (("emb",) if self.EMBED_CPU and i == 0 else ()):
            self.at[c(nm)] = m.vector(H, "tqfp16" if nm == "emb" else "fp16", c(nm))   # emb decoded and still turned, as u
        for seat in range(self.CARD_SEATS):         # a seat's copy of its hand, and its routed sum (▶ SEAT_FIXED)
            got = m.vector(H, "fp16", self.seat_name(c("routed"), seat))
            if seat == 0:
                self.at[c("routed")] = got
            m.buffer(2 * (H + self.TOPK), self.seat_name(c("hand"), seat))
        if self.CHUNK:
            m.buffer(self.CHUNK * self.HANDB, c("hands"))
            m.buffer(self.CHUNK * H * 2, c("rrows"))
            m.buffer(self.RSCRATCH, c("rscratch"))
        m.vector(H, "fp16", c("zero"), _half(np.zeros(H)))
        m.buffer(8 * self.TOPK * self.MINTER, c("scratch"))

    # ── the planes ────────────────────────────────────────────────────────────────────────────────────────────
    def plane(self, l, n, which, k=0):
        p = self.PLANS[k][n]
        at, size = (p.at_up_data, p.up_data) if which == "data" else (p.at_down_lut, p.down_lut)
        return "(nn__element_cache__view %d %d %d %d %d)" % (l, self.TYPE[n], self.WHICH[n], at, size)

    def angle_plane(self, compressed):
        """The rotary table a layer turns its tails by: the window's, or the compressed latents' (YaRN)."""
        return "(nn__element_cache__view %d %d 0 %d %d)" % (self.run_layers[0], self.T_ANG, self.ANG_BYTES if compressed else 0,
                                                       self.ANG_BYTES)

    def ring(self, l, seat=0):
        """Layer `l`'s window ring — seat `seat`'s: that seat's slot of the layer's."""
        return "(nn__element_cache__view %d %d %d %d %d)" % (l, self.T_RING, seat, self.RPLAN.at_up_data, self.RING_BYTES)

    def cache_plan(self, s):
        """Source layer `s`'s cache: its collection, its slot's plan and where its index keys start in the slot."""
        r = self.RATIO[s]
        return self.CTYPE[r], self.CPLANS[r], self.KEYS[r]

    def cache(self, l, which, seat=0):
        """Source layer `l`'s compressed latents (`c`), their index keys (`k`) or its partial group's ring (`r`) — seat
        `seat`'s: that seat's slot of the source's cache."""
        s = self.source(l)
        t, p, keys = self.cache_plan(s)
        if which == "c":
            return "(nn__element_cache__view %d %d %d %d %d)" % (s, t, seat, p.at_up_data, self.CACHE_ROWS[s] * self.HD * 2)
        if which == "k":
            return "(nn__element_cache__view %d %d %d %d %d)" % (s, t, seat, p.at_up_data + keys, self.CACHE_ROWS[s] * self.ID * 2)
        return "(nn__element_cache__view %d %d %d %d %d)" % (s, t, seat, p.at_down_data, 2 * self.RATIO[s] * self.HD * 2)

    def rng(self, buf, at, n):
        return "(nn__vector__view %s %d %d)" % (buf, at, n)

    # ── a mask (▶ `nn_rank1_mask_from_projection.py`) ─────────────────────────────────────────────────────────
    def _mask_layout(self):
        """Where each card keeps the mask's tensors: every card the whole of each site's `r` and its own columns of `v` — at
        the attention its groups' part of wo_b's input, at the shared expert its part of the inner width, whole rotation
        blocks both — so a card's mask is a partial the group's sum adds as it adds the matrix's. `MASK_PLACE[(card, l,
        site)]` the two tensors' (start, count) in halves, after the scratch the verbs' dots take; `MASK_ASK` each card's
        buffer's request."""
        self.MASK_PLACE, self.MASK_ASK, self._mask_data = {}, {}, {}
        if self.b.mask is None:
            return
        from safetensors.numpy import load_file
        t = load_file(self.b.mask["path"])
        for key in t:
            parts = key.split(".")
            if len(parts) != 4 or parts[0] != "layers" or parts[2] not in ("attn", "shared") or parts[3] not in ("r", "v"):
                raise Refused("the mask's %s is not wo_b's or the shared expert's down, which DeepSeek-V4.1 masks" % key)
        self._mask_scratch = 256                               # the dots: a float a row of `v`
        cuts = lambda k: {"attn": (k * self.GC * self.OR, (k + 1) * self.GC * self.OR, self.G * self.OR),
                          "shared": (self.I_AT[k], self.I_AT[k] + self.I_OF[k], self.MINTER)}
        for k in range(self.P):
            at = self._mask_scratch
            for l in self.run_layers:
                for site, (a, z, whole) in cuts(k).items():
                    name = "layers.%d.%s" % (l, site)
                    if name + ".r" not in t:
                        continue
                    r, v = t[name + ".r"], t[name + ".v"]
                    if r.ndim != 2 or v.ndim != 2 or r.shape != (v.shape[0], self.H) or v.shape[1] != whole \
                            or not 1 <= v.shape[0] <= 8:
                        raise Refused("the mask's layer %d %s is %s and %s, where this model's is (rank, %d) and (rank, %d)"
                                      % (l, site, r.shape, v.shape, self.H, whole))
                    place = []
                    for x in (r, np.ascontiguousarray(v[:, a:z])):
                        place.append((at // 2, x.size))
                        at += (2 * x.size + 255) & ~255
                    self.MASK_PLACE[(k, l, site)] = place
                    self._mask_data[(k, l, site)] = (r, v[:, a:z])
            if any(p[0] == k for p in self.MASK_PLACE):
                self.MASK_ASK[k] = max(at, (4 << 20) + 256)

    def _mask_buffers(self, k):
        """Card `k`'s mask buffer, filled, and each of its sites' three cells: views of its `r`, its `v` and the scratch."""
        if not self.MASK_ASK.get(k):
            return
        name = self.sfx("mk", k)
        base = self.m.buffer(self.MASK_ASK[k], name)
        for (k_, l, site), place in self.MASK_PLACE.items():
            if k_ != k:
                continue
            for (start, _), x in zip(place, self._mask_data[(k, l, site)]):
                self.m.write(base + 2 * start, np.ascontiguousarray(x, dtype="<f2").tobytes())
            self.MASK_CELLS[(k, l, site)] = [self.rng(name, *place[0]), self.rng(name, *place[1]),
                                             self.rng(name, 0, self._mask_scratch // 2)]

    def _masked(self, k, l, site):
        """A table's mask cells for card `k`'s site of layer `l`: none where the model has no mask, an integer 0 where it
        leaves this site alone."""
        if self.b.mask is None:
            return []
        return list(self.MASK_CELLS.get((k, l, site), [0]))

    def _tables(self, k):
        """Card `k`'s ai_deepseek_4 plane tables: a layer's attention site (`at`), its MoE site (`mo`) — its own heads, groups
        and inner width under tensor parallelism — and, with card 0's, the CPU's experts' (`ex`). ▶ the package's
        `contracts/objects/layer.cuh` for what each cell is."""
        m, b, H, s, n = self.m, self.b, self.H, "self_attn.", lambda name: self.sfx(name, k)
        pair = lambda l, x: [self.plane(l, x, "data", k), self.plane(l, x, "lut", k)]
        data = lambda l, x: self.plane(l, x, "data", k)
        d = lambda l, x: b.record(l, x).d
        hc = lambda l, site: [data(l, "hc_%s_%s" % (site, x)) for x in ("fn", "base", "scale")]
        head = [H, self.MULT, self.ITERS]
        # each seat's sites (▶ SEAT_FIXED): the same planes over its own mixes, its ring and cache, its selections and its
        #   MoE scratch, under its own names; seat 0's the names themselves, and in a group only seat 0
        for seat in range(self.CARD_SEATS):
            sn = lambda name, seat=seat: self.seat_name(n(name), seat)              # noqa: E731
            for i, l in enumerate(self.run_layers):
                earlier = n("mix_in") if i == 0 else sn("mixb")
                mats = [s + x + ".weight" for x in ("wq_a", "wkv", "wq_b", "wo_a", "wo_b")]
                m.table(sn("at%d" % l), hc(l, "attn") + [data(l, "input_layernorm.weight"), sn("mixa"), earlier]
                        + [c for x in mats for c in pair(l, x)]
                        + [data(l, s + "q_norm.weight"), data(l, s + "kv_norm.weight"), data(l, s + "attn_sink"), self.ring(l, seat),
                           self.angle_plane(bool(self.RATIO[l])), n("scores"), n("signs"), n("ascratch")]
                        + head + [self.QHC, self.HD, self.RD, self.QR, self.OR, self.GC, self.W] + [d(l, x) for x in mats]
                        + [self.EPSILON, self.HC_EPS] + self._compressed(l, k, seat) + self._masked(k, l, "attn"))
                mats = ["mlp.shared_experts.%s_proj.weight" % x for x in ("gate", "up", "down")]
                mo = (hc(l, "ffn") + [data(l, "post_attention_layernorm.weight"), sn("mixb"), sn("mixa"),
                                      data(l, "mlp.gate.weight"), data(l, "mlp.gate.e_score_correction_bias")]
                      + [c for x in mats for c in pair(l, x)] + [n("signs"), sn("mscratch")]
                      + head + [self.EXPERTS, self.TOPK, self.I_OF[k]] + [d(l, x) for x in mats]
                      + [self.EPSILON, self.HC_EPS, self.RSCALE, self.LIMIT] + self._masked(k, l, "shared"))
                m.table(sn("mo%d" % l), mo)
                if self.VIS and k == 0:
                    # a picture's rows: the same site, the router's bias the layer's for pictures (▶ AI_DEEPSEEK_4__MOE__BIAS)
                    m.table("mv%d" % l, mo[:7] + [self._vplane("bias_vl.%d" % l)] + mo[8:])
            for l in self.run_layers:
                if l in self.ENGRAM:
                    m.table(sn("en%d" % l), [sn("eng%d" % l)] + pair(l, "engram.wkv.weight")
                            + [n("engw%d" % l), n("signs"), n("escratch")]
                            + [H, self.MULT, self.ENG.width, d(l, "engram.wkv.weight"), self.EPSILON])
        if self.NK:
            kp = self.KPLANS[k]
            for l in self.run_layers:
                m.table(n("ek%d" % l), [n("signs"), n("zero_h"), n("kscratch"), l, self.T_CEXP, kp.at_up_lut - kp.at_up_data,
                                        kp.at_down_data - kp.at_up_data, kp.at_down_lut - kp.at_up_data, H, self.I_OF[k],
                                        self.EXPERTS, self.TOPK, self.E_D, 0, self.NK, self.CARD_CELL, self.LIMIT])
        if self.CARD_GB:
            # the card's tier: a layer's experts table over every expert (its picks the ones the tier holds and the visit
            #   gives this card), the layers copied into RAM its sources — their arrays made once, read by every card's
            #   tier — and the tier itself, a layer's slice every card keeps in a group
            p = self.EPLAN
            fed = {}
            for l in self.run_layers:
                cells = [l, self.T_CEXP, p.at_up_lut - p.at_up_data, p.at_down_data - p.at_up_data, p.at_down_lut - p.at_up_data,
                         H, self.MINTER, self.EXPERTS, self.TOPK, self.E_D, 0, self.EXPERTS, self.CARD_CELL, self.LIMIT]
                m.table(n("exk%d" % l), [n("signs"), n("zero_h"), n("kscratch")] + cells)
                if self.T_SLICE is not None:
                    m.table(n("exs%d" % l), [n("signs"), n("zero_h"), self._slice_plane("scratch")] + cells)
                if self.SOCKETS > 1 and all((l, s) in self.SRC for s in range(self.SOCKETS)):
                    if k == 0:                     # part s of expert x at x · sockets + s (▶ nn's SOURCES)
                        self._int_array("src%d" % l, [self.SRC[(l, s)][x] for x in range(self.EXPERTS) for s in range(self.SOCKETS)])
                    fed[l] = "src%d" % l
                elif self.SOCKETS == 1 and self.SRC.get(l):
                    if k == 0:
                        self._int_array("src%d" % l, self.SRC[l])
                    fed[l] = "src%d" % l
            self._FED[k] = fed
            self._tier(k)
        if k != 0:
            return
        for cpu in self.CPUS:                 # each socket's over its part of every expert: its plan, its width
            s = cpu["part"]
            p, width = self.SPLANS[s], self.SPARTS[s][1]
            m.act_as(cpu["w"])
            c = lambda name, s=s: self.cn(s, name)
            for l in self.run_layers:
                cells = [l, 0, p.at_up_lut - p.at_up_data, p.at_down_data - p.at_up_data, p.at_down_lut - p.at_up_data, H, width,
                         self.EXPERTS, self.TOPK, self.E_D, self.NK, self.EXPERTS - self.NK, self.CPU_CELL, self.LIMIT]
                m.table("ex%d_%d" % (l, s), [c("signs"), c("zero"), c("scratch")] + cells + self._backing(l, cpu["w"]))
                if self.CHUNK:                # a chunk's: the same experts, `experts_rows`' scratch
                    m.table("exr%d_%d" % (l, s), [c("signs"), c("zero"), c("rscratch")] + cells + self._backing(l, cpu["w"]))
        m.act_as(k)

    def _tier(self, k):
        """Card `k`'s tier table (▶ `expert_tier.tier`), with the share of its slots a layer every card keeps in a group —
        none until it is known (`_from_speeds`)."""
        p, part = self.EPLAN, self.CARD_SHARED or 0.0
        shared = int(round(part * self.CARD_SLOTS / len(self.run_layers))) if self.P > 1 else 0
        # over two sockets, every expert in two parts of their own widths, each its socket's plan (NN-167, nn's PART_SHAPES)
        parts, plan0 = (self.SOCKETS, self.SPLANS[0]) if self.SOCKETS > 1 else (1, p)
        shapes = [(w, self.SPLANS[s]) for s, (_, w) in enumerate(self.SPARTS)] if self.SOCKETS > 1 else None
        # from the disk the tier is fed from each socket's cache (nn's EXCLUSIVE 2: part s in worker CPU + s's), not sources
        disk = self.EXPERTS_FROM == "disk"
        expert_tier.tier(self.m, self.sfx("tier_card", k), self.T_CEXP, self.EXPERTS, self.TOPK, self.H, self.MINTER, p, self.LAYERS,
                         None if disk else self._FED[k], parts, plan0, self.GATE_ROW, self.DOWN_ROW, self.CARD_LANDING or 1,
                         self.CARD_LANDING_LINE, ranks=self.P, shared=shared, part_shapes=shapes,
                         slots=dict(worker=self.CPU, type=0) if disk else None,
                         stream=self.T_STREAM, stream_batch=expert_tier.STREAM_BATCH,
                         # ⭐ A PROMPT STREAMED FROM THE DISK (NN-165): an expert a slice picks that the cache does not hold
                         #   read into it from the layer's file, a batch ahead of its copy to the ring — over two sockets
                         #   each part into its socket's cache from its own file, the stitch joining them on the card
                         backings={l: [self.BACKING[(c["w"], l)] for c in self.CPUS] if self.SOCKETS > 1
                                   else self.BACKING[(self.CPU, l)] for l in self.run_layers}
                         if disk and self.T_STREAM is not None else None)

    def _slice_plane(self, name):
        """A part of the slice (▶ `_plan`'s SLICE) as a plane of its slot: a view the rows' verbs read and write."""
        at, size = self.SLICE[name]
        return "(nn__element_cache__view 0 %d 0 %d %d)" % (self.T_SLICE, at, size)

    def _from_speeds(self):
        """`card_shared` "auto" in a group and `card_landing` "auto": a CPU pick against a card expert and an expert's
        copy, timed here (▶ `expert_tier.speeds` — the first fed layer's first experts, the head's product on card 0
        priced to a routed expert's bytes; `expert_tier.copy_seconds` over the head's codes, as it calibrates no line), the
        slice and a visit's landings from them, and every card's tier made again with them."""
        m, card = self.m, self._seat_card if self.NC > 1 else CARD
        l = next((l for l in self.run_layers if l in self._FED[0]), self.run_layers[0])
        cpu_s, card_s = expert_tier.speeds(m, card, self.CPU, "picks", list(range(self.TOPK)),
                                           "(ai_deepseek_4__experts c_hand picks ex%d_0 c_routed)" % l,
                                           self.EPLAN.slot_bytes / expert_tier.head_bytes(self.HPLAN))
        calibrated = (getattr(self, "CALIBRATION", None) or {}).get("copy_ms")
        copy_s = calibrated / 1e3 if calibrated else expert_tier.copy_seconds(m, card, self.HEAD_AT + self.HPLAN.at_up_data,
                                                                              min(self.EPLAN.slot_bytes, self.HPLAN.up_data))
        if self.CARD_SHARED is None:
            self.CARD_SHARED = expert_tier.slice_of(cpu_s, card_s)
        self.CARD_SPEEDS = dict(cpu_ms=cpu_s * 1e3, card_ms=card_s * 1e3, ratio=cpu_s / max(card_s, 1e-12), shared=self.CARD_SHARED)
        self.CARD_SPEEDS["copy_ms"] = copy_s * 1e3
        if self.CARD_LANDING is None:
            self.CARD_LANDING = expert_tier.landing_of(cpu_s, copy_s)
        self.CARD_SPEEDS["landing"] = self.CARD_LANDING
        if self.NC > 1:                         # a conversation a card: the card loading now, its tier by the program's names
            m.act_as(card)
            self._tier(0)
            expert_tier.bind(m, {card: "tier_card"}, len(self.workers()))
            return
        for k in range(self.P):
            m.act_as(k)
            self._tier(k)
        m.act_as(CARD)
        expert_tier.bind(m, {k: self.sfx("tier_card", k) for k in range(self.P)}, len(self.workers()))

    def _int_array(self, name, values):
        """A node array of integers, bound by name — filled a hundred at a time, as a program must fit one heap chunk."""
        m = self.m
        m.node_array(name, len(values))
        for at in range(0, len(values), 100):
            m.must("(begin %s (< 0 1))" % " ".join("(sys__node_array__set %s %d %d)" % (name, i, v)
                                                     for i, v in enumerate(values[at:at + 100], at)),
                   "the array %s" % name, "sys__value_true")

    def _compressed(self, l, k=0, seat=0):
        """A compressing layer's cells past its table (▶ AI_DEEPSEEK_4__CMP__*): its source's cache, the source's own
        compressor where this is the source (its maps, norm and ring), and the rows it gathers to attend — card `k`'s,
        over seat `seat`'s cache, selection and candidates."""
        r, n = self.RATIO[l], lambda name: self.sfx(name, k)
        sn = lambda name: self.seat_name(n(name), seat)                                   # noqa: E731
        if not r:
            return []
        cw = lambda x: "self_attn.compressor.%s.weight" % x
        if l in self.SOURCES:
            gate = [self.plane(l, cw("wgate"), "data", k), self.plane(l, cw("wgate"), "lut", k)] if r > 1 else [n("signs"), n("signs")]
            comp = ([self.plane(l, cw("wkv"), "data", k), self.plane(l, cw("wkv"), "lut", k)] + gate
                    + [self.plane(l, cw("norm"), "data", k), self.cache(l, "r", seat), n("czero")])
            d = [self.b.record(l, cw("wkv")).d, self.b.record(l, cw("wgate")).d if r > 1 else 0]
        else:
            comp, d = [n("signs")] * 7, [0, 0]
        ix, data = "self_attn.indexer.", lambda x: self.plane(l, x, "data", k)
        pair = lambda x: [self.plane(l, x, "data", k), self.plane(l, x, "lut", k)]
        own = [ix + "wq_b.weight", ix + "weights_proj.weight"]
        idx = ([self.cache(l, "k", seat)] + (pair(own[0]) + pair(own[1]) if l in self.INDEXERS else [n("signs")] * 4)
               + (pair(ix + "wk.weight") + [data(ix + "k_norm.weight")] if l in self.SOURCES else [n("signs")] * 3)
               + [n("iscores%d" % self.indexer(l)), sn("isel%d" % self.indexer(l)), 1 if l in self.INDEXERS else 0, self.IH,
                  self.ID]
               + [self.b.record(l, x).d if l in self.INDEXERS else 0 for x in own]
               + [self.b.record(l, ix + "wk.weight").d if l in self.SOURCES else 0])
        role = self.candidate_role(l)
        cand = [sn("cand"), n("cscratch"), role, self.CAND_BLOCKS, self.CAND_BLOCK] if role else []
        return ([self.cache(l, "c", seat)] + comp + [n("gather"), r, 1 if l in self.SOURCES else 0, self.CACHE_ROWS[self.source(l)],
                                               self.TOPK_C] + d + idx + cand)

    # ── ③ the program ────────────────────────────────────────────────────────────────────────────────────────
    def _layer(self, l):
        """Layer `l` at the position `pos` on card 0: its attention site, its MoE site with the CPU's experts — under tensor
        parallelism each site's output the group's sum."""
        H, CPU = self.H, self.CPU
        tp = " GROUP tsum" if self.P > 1 else ""
        engram = "(ai_deepseek_4__engram streams en%d) " % l if l in self.ENGRAM else ""
        mine = "(ai_deepseek_4__experts hand picks ek%d routed_k) " % l if self.NK else ""
        add = " (nn__vector__add routed routed_k routed)" if self.NK or self.CARD_GB else ""
        # ⭐ A TIER'S CARD FIRST: its visit marks the picks the cards compute before the CPU reads them, and the card's share
        #   is queued; the CPU starts after it, and the writes a promotion held back go once the CPU is done
        tier = "(ai_deepseek_4__experts hand picks exk%d routed_k %s) " % (l, expert_tier.BINDING) if self.CARD_GB else ""
        written = " (nn__expert_tier__written %s)" % expert_tier.BINDING if self.CARD_GB else ""
        # ⭐ EVERY EXPERT ON THE CARDS (`card_experts` all of them): the cards' sum is the layer's, and the CPU — which holds
        #   none — is not started and waited for at every layer
        if self.NK == self.EXPERTS:
            return (engram + "(ai_deepseek_4__attention streams at%d pos%s) (ai_deepseek_4__route streams mo%d hand picks) %s"
                    "(ai_deepseek_4__shared hand mo%d) (ai_deepseek_4__close streams mo%d routed_k%s)" % (l, tp, l, mine, l, l, tp))
        return (engram + "(ai_deepseek_4__attention streams at%d pos%s) (ai_deepseek_4__route streams mo%d hand picks) %s"
                "(let (%s) %s(ai_deepseek_4__shared hand mo%d) %s%s %s)%s (ai_deepseek_4__close streams mo%d routed%s)"
                % (l, tp, l, tier, self._socket_starts("xf%d" % l, "expert_sum"), mine, l, self._socket_waits("expert_sum"),
                   written, self._socket_gather("expert_sum", "routed", 2 * H, H), add, l, tp))

    def _answers(self, what):
        """The names the card binds its sockets' answers to: `what` and the socket's part."""
        return ["%s%d" % (what, c["part"]) for c in self.CPUS]

    def _socket_starts(self, program, what):
        """Every socket handed its part of `program` (`xf{l}`, `xr{l}`), its answer bound to its name of `what` — a `let`'s
        bindings, `(<what><part> (sys__scheduler__add <its worker> names <program>_<part>))`."""
        return " ".join("(%s (sys__scheduler__add %d names %s_%d))" % (a, c["w"], program, c["part"])
                        for a, c in zip(self._answers(what), self.CPUS))

    def _socket_waits(self, what):
        """Every socket's answer, bound to its name of `what`, waited on."""
        return " ".join("(sys__answer__wait %s)" % a for a in self._answers(what))

    def _socket_gather(self, what, into, nbytes, halves, held=False):
        """Every socket's share of a sum — the buffer its answer, bound to its name of `what`, comes to — copied across
        and added into the card's `into`: the first socket's straight in, every other's into `into<part>` and then added;
        `nbytes` and `halves` its length (an expression where it is a chunk's). `held` where the names are bound to the
        buffers themselves, as a step continued on the answers has them."""
        out = []
        for a, c in zip(self._answers(what), self.CPUS):
            s, src = c["part"], a if held else "(sys__answer__wait %s)" % a
            if s == 0:
                out.append("(nn__buffer__copy %s %s %s)" % (src, into, nbytes))
            else:
                share = lambda buf: "(nn__vector__view %s 0 %s nn__vector__datatype__fp16)" % (buf, halves)   # noqa: E731
                out.append("(nn__buffer__copy %s %s%d %s) (nn__vector__add %s %s %s)"
                           % (src, into, s, nbytes, share(into), share("%s%d" % (into, s)), share(into)))
        return " ".join(out)

    def _tp_layers(self, k):
        """Every layer at the position in TP_POS on card `k` past the first, by its own names: the same sites as card 0's,
        its partials added in the group's reduces, the routed experts none of its share (card 0 adds the CPU's sum)."""
        n, pos = (lambda name: self.sfx(name, k)), "(nth TP_POS 0)"
        out = []
        for l in self.run_layers:
            if l in self.ENGRAM:
                out.append("(ai_deepseek_4__engram %s %s)" % (n("streams"), n("en%d" % l)))
            mine = ("(ai_deepseek_4__experts %s %s %s %s) " % (n("hand"), n("picks"), n("ek%d" % l), n("routed_k")) if self.NK else
                    "(ai_deepseek_4__experts %s %s %s %s %s) " % (n("hand"), n("picks"), n("exk%d" % l), n("routed_k"), expert_tier.BINDING)
                    if self.CARD_GB else "")
            out.append("(ai_deepseek_4__attention %s %s %s GROUP %s) (ai_deepseek_4__route %s %s %s %s) %s(ai_deepseek_4__shared %s %s) "
                       "(ai_deepseek_4__close %s %s %s GROUP %s)%s"
                       % (n("streams"), n("at%d" % l), pos, n("tsum"), n("streams"), n("mo%d" % l), n("hand"), n("picks"), mine,
                          n("hand"), n("mo%d" % l), n("streams"), n("mo%d" % l), n("routed_k") if self.NK or self.CARD_GB else n("zero_h"),
                          n("tsum"), " (nn__expert_tier__written %s)" % expert_tier.BINDING if self.CARD_GB else ""))
        return " ".join(out)

    def _procedures(self):
        m, H = self.m, self.H
        # the token's row of the embedding table, un-rotated (Rᵀu = S ⊙ H·u), into e — and into every stream; with the
        # table the CPU worker's (EMBED_CPU), decoded there (`xe`, answered as c_emb) and copied across
        if self.EMBED_CPU:
            m.act_as(self.CPU)
            m.closure_form("xe", "(let ((tok (nth EMB_TOK 0))) (nn__vector__convert (nn__vector__matrix_row c_embedding tok) c_emb) c_emb)")
            m.act_as(CARD)
            m.defun("(defun (embed_e tok) (begin (sys__node_array__set EMB_TOK 0 tok) "
                    "(let ((emb_row (sys__scheduler__add %d names xe))) (nn__buffer__copy (sys__answer__wait emb_row) u %d)) "
                    "(nn__hadamard__rotate u ones512 hu %d) (nn__vector__pointwise_multiply hu signs_row e)))" % (self.CPU, 2 * H, H))
        else:
            m.defun("(defun (embed_e tok) (begin (nn__vector__convert (nn__vector__matrix_row EMBEDDING tok) u) "
                    "(nn__hadamard__rotate u ones512 hu %d) (nn__vector__pointwise_multiply hu signs_row e)))" % H)
        m.defun("(defun (embed tok) (begin (embed_e tok) %s (type e)))" % self._spread(0))
        # the head: the streams collapsed by the last site's mix (the model's `hc_pre` before its norm), the norm, the logits
        logits = ("(nn__vector__attention_hyper_connection_collapse_fp32 streams mixb hm %d %d) (nn__vector__rmsnorm_fp32_fp16_fp16 hm fnw %r hn) "
                  "(nn__hadamard__rotate hn signs hnr %d) "
                  "(nn__turboquant__gemv (nn__element_cache__view 0 %d 0 %d %d) (nn__element_cache__view 0 %d 0 %d %d) hnr logits_h %d %d %d)"
                  % (H, self.MULT, self.EPSILON, H, self.T_HEAD, self.HPLAN.at_up_data, self.HPLAN.up_data, self.T_HEAD,
                     self.HPLAN.at_down_lut, self.HPLAN.down_lut, self.VOCAB, H, self.HEAD_BITS))
        m.defun("(defun (head) (begin %s (nn__result__argmax logits_h res) (nn__result__read res)))" % logits)
        m.defun("(defun (head_logits) (begin %s (type hm)))" % logits)
        m.defun("(defun (logits) (begin %s))" % logits)
        m.load_source(self.folder.program("sampling"))
        m.load_source(self.folder.program("generate"))
        # each socket its own: its hand's copy, its part of the six, its share — answered as the buffer it computed into
        for cpu in self.CPUS:
            s = cpu["part"]
            c = lambda name, s=s: self.cn(s, name)
            m.act_as(cpu["w"])
            for l in self.run_layers:
                m.closure_form("xf%d_%d" % (l, s), "(begin (nn__buffer__copy hand %s %d) (ai_deepseek_4__experts %s picks ex%d_%d %s) %s)"
                               % (c("hand"), 2 * (self.H + self.TOPK), c("hand"), l, s, c("routed"), c("routed")))
                if self.CHUNK:                # a chunk's experts: its hands across, every expert they picked once
                    m.closure_form("xr%d_%d" % (l, s), "(begin (nn__buffer__copy hands %s (* (nth ROWS_N 0) %d)) "
                                   "(ai_deepseek_4__experts_rows %s exr%d_%d %s (nth ROWS_N 0)) %s)"
                                   % (c("hands"), self.HANDB, c("hands"), l, s, c("rrows"), c("rrows")))
        m.act_as(self.CPU)
        # ⭐ EVERY OTHER CARD OF THE GROUP: its layers, a closure form — from card 0's embedding (`tp_first`: the group's reduce of
        #   its zeros with card 0's embedding, into every stream) or from the streams already there (`tp_given`)
        for k in range(1, self.P):
            m.act_as(k)
            n = lambda name: self.sfx(name, k)
            m.closure_form(n("tp_first"), "(begin (nn__vector__partials_reduce GROUP %s %s %d) %s %s (type %s))"
                           % (n("zero_h"), n("e"), H, self._spread(k), self._tp_layers(k), n("streams")))
            m.closure_form(n("tp_given"), "(begin %s (type %s))" % (self._tp_layers(k), n("streams")))
            if self.CHUNK:
                m.closure_form(n("tp_rows"), self._tp_rows(k))
            if self.T_SLICE is not None:
                m.closure_form(n("tp_slice"), self._tp_slice(k))
        m.act_as(CARD)
        m.closure_starter_bindings("names")
        for l in self.run_layers:
            m.defun("(defun (lay%d pos) (begin %s (type streams)))" % (l, self._layer(l)))
        lays = " ".join("(lay%d pos)" % l for l in self.run_layers)
        if self.P == 1:
            m.defun("(defun (layers pos) (begin %s (type streams)))" % lays)
            m.defun("(defun (position tok pos) (begin (embed tok) %s (type streams)))" % lays)
            if self.CHUNK:
                self._rows_procedures()
            if self.SEATS > 1:
                self._chain_procedures()
            return
        # every other card handed its closure form, its answer bound as `group_card<k>` for the let's body (`asks`), and waited
        #   on once card 0's own layers are done (`wait`)
        asks = lambda pic: " ".join("(group_card%d (sys__scheduler__add %d names %s))" % (k, k, self.sfx(pic, k)) for k in range(1, self.P))
        wait = " ".join("(sys__answer__wait group_card%d)" % k for k in range(1, self.P))
        m.defun("(defun (layers pos) (begin (sys__node_array__set TP_POS 0 pos) (let (%s) %s %s) (type streams)))"
                % (asks("tp_given"), lays, wait))
        m.defun("(defun (position tok pos) (begin (sys__node_array__set TP_POS 0 pos) (let (%s) (embed_e tok) "
                "(nn__vector__partials_reduce GROUP e e %d) %s %s %s) (type streams)))" % (asks("tp_first"), H, self._spread(0), lays, wait))
        if self.CHUNK:
            self._rows_procedures(asks("tp_rows"), wait)

    def _chain_procedures(self):
        """⭐ A SEAT'S POSITION AS A CHAIN OF STEPS (NN-155 ④, as the Qwen MoE's): `lay{l}` cut where it waits. A step runs
        a layer's n-gram memory, its attention and its router, hands the CPU the layer's experts, runs the shared expert
        and ends continued on the CPU's answer (▶ sys's `sys__scheduler__continue`); the next step — `chain_close{l}`, once
        that answer is filled, each answer's name bound to the buffer it came to — copies the routed sum across from it,
        closes the layer and asks the next layer's experts. So the card's worker is free while the CPU computes, and another
        seat's step runs meanwhile. The same verbs over the same buffers in the same order as `lay{l}`: the chain's
        arithmetic is the whole position's. Each seat runs in a view of its own (▶ `_seat_views`): the program's names
        bound to that seat's buffers and tables, `names` the view the CPU computes its experts in. What its steps carry
        between them is in HERE: 0 the position, 1 how it ends (▶ `chain_ends`). ⛔ A PARAMETER IS A NAME LIKE ANY OTHER,
        bound while its procedure runs: hence `ending`, not `e`."""
        m, H, run = self.m, self.H, self.run_layers
        m.defun("(defun (chain_ends ending) (if (eq? ending 1) (head) (begin (if (eq? ending 2) (head_logits) (type streams)) 0)))")
        # ⭐ A CARD'S TIER IN THE CHAIN (NN-167): its visit marks the picks it computes before the CPU is handed the layer,
        #   as `lay{l}` does; the writes a promotion held back go once the CPU's answer is in, and the card's share is added
        tier = (lambda l: "(ai_deepseek_4__experts hand picks exk%d routed_k %s) " % (l, expert_tier.BINDING)) if self.CARD_GB else (lambda l: "")
        written = "(nn__expert_tier__written %s) " % expert_tier.BINDING if self.CARD_GB else ""
        add = " (nn__vector__add routed routed_k routed)" if self.CARD_GB else ""
        for i, l in enumerate(run):
            engram = "(ai_deepseek_4__engram streams en%d) " % l if l in self.ENGRAM else ""
            m.defun("(defun (chain_ask%d) (begin %s(ai_deepseek_4__attention streams at%d (nth HERE 0)) "
                    "(ai_deepseek_4__route streams mo%d hand picks) %s(let (%s) "
                    "(begin (ai_deepseek_4__shared hand mo%d) (sys__scheduler__continue %s 0 chain_close%d '(%s))))))"
                    % (l, engram, l, l, tier(l), self._socket_starts("xf%d" % l, "expert_sum"),
                       l, self.CHAIN_CARD, l, " ".join(self._answers("expert_sum"))))
            after = "(chain_ask%d)" % run[i + 1] if i + 1 < len(run) else "(chain_ends (nth HERE 1))"
            # inline, as every step of a seat's (▶ `_run`): it keeps the card's scratch between its verbs (NN-159)
            m.closure_form("chain_close%d" % l, "(sys__scheduler__compute_inline '(begin %s%s%s "
                           "(ai_deepseek_4__close streams mo%d routed) %s))"
                           % (written, self._socket_gather("expert_sum", "routed", 2 * H, H, held=True), add, l, after))
        # the position's first step: its token in, the first layer's experts asked
        m.defun("(defun (chain_position tok pos ending) (begin (sys__node_array__set HERE 0 pos) "
                "(sys__node_array__set HERE 1 ending) (embed tok) (chain_ask%d)))" % run[0])

    def _rows_procedures(self, asks="", wait=""):
        """A chunk of positions as rows (▶ `prefill`): `(rows_chunk first n)` embeds the chunk's tokens (TOKS) into the
        rows' streams, every row's first mix the one-hot `mix_in`, runs every layer over them — `(rl{l} first n)`: the
        n-gram memory a row at a time where the layer has it; the attention site over the rows (`attention_rows`, its
        matrices once a chunk, each row's attention in position order, its mix in its record of `amix`); the router over
        every row (`route_rows`, the picks in the rows' hands, the rotated inputs in `xrows`); the routed experts on the
        CPU once over the chunk; the shared expert and the close over the rows (`close_rows`) — and leaves the last row's
        streams and mix where the head reads them. A chunk's experts can take longer than `sys__answer__wait` waits
        where the computation cannot park, so the card asks `sys__answer__ready` of each answer until it is filled, then
        collects (as GLM's chunks do). Over a group (`asks` the `let`'s bindings of the other cards' `tp_rows` answers
        and `wait` the waits on them, ▶ `_tp_rows`): the chunk's place and length in TP_ROWS, its embedding the group's
        sum, and both sites' rows each the group's sum."""
        m, H, MH2, MIXH = self.m, self.H, 2 * self.MULT * self.H, MIX_BYTES // 2
        tp = " GROUP tsums" if self.P > 1 else ""
        row = lambda buf, n: "(nn__vector__view %s (* t %d) %d)" % (buf, n, n)
        row16 = lambda buf, n: "(nn__vector__view %s (* t %d) %d nn__vector__datatype__fp16)" % (buf, n, n)   # noqa: E731
        MH = self.MULT * H                                                     # a row of the streams, in floats
        stream = row("srows", MH2)
        def rl(name, l, eng, mo):
            m.defun("(defun (%s%d first n) (let ((t 0)) %s"
                    "(ai_deepseek_4__attention_rows srows at%d first n amix bmix awork%s)"
                    " (ai_deepseek_4__route_rows srows %s%d hands n amix bmix xrows awork) "
                    "(let (%s) %s"
                    " %s)"
                    " (ai_deepseek_4__close_rows srows %s%d xrows rrows n bmix awork%s)"
                    " n))"
                    % (name, l, eng, l, tp, mo, l, self._socket_starts("xr%d" % l, "expert_sums"),
                       " ".join("(while '(sys__eq (sys__answer__ready %s) (< 1 0)) '(< 0 1))" % a for a in self._answers("expert_sums")),
                       self._socket_gather("expert_sums", "rrows", "(* n %d)" % (2 * H), "(* n %d)" % H),
                       mo, l, tp))
        for l in self.run_layers:
            eng = ""
            if l in self.ENGRAM:
                W = self.ENG.width
                eng = ("(while '(< t n) '(begin (nn__vector__copy %s eng%d) (ai_deepseek_4__engram %s en%d) (set! t (+ t 1)))) "
                       % (row16("erows%d" % l, W), l, stream, l))
            rl("rl", l, eng, "mo")
            if self.VIS:
                # ⭐ A PICTURE'S ROWS: no n-gram memory (the release shuts its gate on them) and the router's bias for
                #   pictures — a chunk of them holds nothing else (▶ `prefill`)
                rl("rlv", l, "", "mv")
        if self.VIS:
            # a picture's chunk: embedded as any chunk, its rows then written over the streams (▶ `_rows`), then its layers
            m.defun("(defun (rows_pictures first n) (begin %s"
                    " (nn__buffer__copy (nn__vector__view srows (* (- n 1) %d) %d) streams %d)"
                    " (nn__buffer__copy (nn__vector__view bmix (* (- n 1) %d) %d) mixb %d) (type streams)))"
                    % (" ".join("(rlv%d first n)" % l for l in self.run_layers), MH2, MH2, 2 * MH2, MIXH, MIXH, 2 * MIXH))
        if self.T_SLICE is not None:
            # ⭐ A SLICE READ LAYER-MAJOR (▶ `_prefill_streamed`): chunk `c` of `k` (`w` rows, the last `last_n`) its own
            #   rows of the slice's parts; the layer's routed experts over all the slice's rows on the card — the note gives
            #   the tier every pick, none promoted (its line past any slice's picks), the rest streamed through its ring
            v = self._slice_plane if self.P == 1 else (lambda name: "slice_" + name)    # a group's card 0: its bound parts
            part = lambda name, halves: "(nn__vector__view %s (* (* c w) %d) (* n %d))" % (v(name), halves, halves)
            at_row = lambda name, halves: "(nn__vector__view %s (* (+ (* c w) t) %d) %d)" % (v(name), halves, halves)
            at_row16 = lambda name, halves: "(nn__vector__view %s (* (+ (* c w) t) %d) %d nn__vector__datatype__fp16)" % (   # noqa: E731
                v(name), halves, halves)
            HH, K = self.HANDB // 2, self.TOPK
            line = (self.SLICE_ROWS * K + 1) + expert_tier.NOTE_STREAM
            sp = " ".join("(nn__vector__convert_fp16_fp32 e (nn__vector__view %s (+ (* t %d) %d) %d nn__vector__datatype__fp32))"
                          % (v("srows"), MH, j * H, H) for j in range(self.MULT))
            if self.P == 1:
                m.defun("(defun (slice_embed all) (let ((t 0)) (while '(< t all) '(begin (embed_e (nth TOKS t)) %s"
                        " (nn__buffer__copy mix_in (nn__vector__view %s (* t %d) %d) %d) (set! t (+ t 1)))) all))"
                        % (sp, v("bmix"), MIXH, MIXH, 2 * MIXH))
            else:
                # a group's: card 0's rows' embeddings, the group's sum of them — the other cards' zeros — spread into the
                #   streams of every card's slice as one card's are (▶ `_tp_slice`)
                m.defun("(defun (slice_embed all) (let ((t 0)) (while '(< t all) '(begin (embed_e (nth TOKS t)) "
                        "(nn__vector__copy e (nn__vector__view %s (* t %d) %d nn__vector__datatype__fp16)) (set! t (+ t 1)))) "
                        "(nn__vector__partials_reduce GROUP %s %s (* all %d)) %s all))"
                        % (v("erows_e"), H, H, v("erows_e"), v("erows_e"), H, self._slice_spread(0)))
            for l in self.run_layers:
                eng = ""
                if l in self.ENGRAM:
                    W = self.ENG.width
                    eng = ("(set! t 0) (while '(< t n) '(begin (nn__vector__copy %s eng%d) (ai_deepseek_4__engram %s en%d) "
                           "(set! t (+ t 1)))) " % (at_row16("erows%d" % l, W), l, at_row("srows", MH2), l))
                m.defun("(defun (sl%d first k last_n w) (let ((c 0) (n w) (t 0) (all (+ (* (- k 1) w) last_n))) "
                        "(while '(< c k) '(begin (set! n (if (eq? c (- k 1)) last_n w)) %s"
                        "(ai_deepseek_4__attention_rows %s at%d (+ first (* c w)) n %s %s awork%s) "
                        "(ai_deepseek_4__route_rows %s mo%d %s n %s %s %s awork) (set! c (+ c 1)))) "
                        "(nn__expert_tier__note %s %s %d all %d %d %d) "
                        "(ai_deepseek_4__experts_rows %s exs%d %s all %s) (set! c 0) "
                        "(while '(< c k) '(begin (set! n (if (eq? c (- k 1)) last_n w)) "
                        "(ai_deepseek_4__close_rows %s mo%d %s %s n %s awork%s) (set! c (+ c 1)))) all))"
                        % (l, eng, part("srows", MH2), l, part("amix", MIXH), part("bmix", MIXH), tp,
                           part("srows", MH2), l, part("hands", HH), part("amix", MIXH), part("bmix", MIXH), part("xrows", H),
                           v("hands"), expert_tier.BINDING, l, self.HANDB, self.HANDB - 8 * K, line,
                           v("hands"), l, v("rrows"), expert_tier.BINDING,
                           part("srows", MH2), l, part("xrows", H), part("rrows", H), part("bmix", MIXH), tp))
            layers = " ".join("(sl%d first k last_n w)" % l for l in self.run_layers)
            last = (" (nn__buffer__copy (nn__vector__view %s (* (- all 1) %d) %d) streams %d)"
                    " (nn__buffer__copy (nn__vector__view %s (* (- all 1) %d) %d) mixb %d)"
                    % (v("srows"), MH2, MH2, 2 * MH2, v("bmix"), MIXH, MIXH, 2 * MIXH))
            if self.P == 1:
                m.defun("(defun (rows_slice first k last_n w) (let ((all (+ (* (- k 1) w) last_n))) (slice_embed all) %s%s"
                        " (type streams)))" % (layers, last))
            else:
                # a group's: the slice's place and shape in TP_SLICE, every other card handed its closure form (`tp_slice`), its
                #   answer waited on once card 0's own layers are done
                slice_asks = " ".join("(group_card%d (sys__scheduler__add %d names %s))" % (k, k, self.sfx("tp_slice", k))
                                      for k in range(1, self.P))
                slice_wait = " ".join("(sys__answer__wait group_card%d)" % k for k in range(1, self.P))
                m.defun("(defun (rows_slice first k last_n w) (let ((all (+ (* (- k 1) w) last_n))) "
                        "(sys__node_array__set TP_SLICE 0 first) (sys__node_array__set TP_SLICE 1 k) "
                        "(sys__node_array__set TP_SLICE 2 last_n) (sys__node_array__set TP_SLICE 3 w) "
                        "(let (%s) (slice_embed all) %s%s %s) (type streams)))" % (slice_asks, layers, last, slice_wait))
        if self.P == 1:
            spread = " ".join("(nn__vector__convert_fp16_fp32 e (nn__vector__view srows (+ (* t %d) %d) %d nn__vector__datatype__fp32))"
                              % (MH, j * H, H) for j in range(self.MULT))
            m.defun("(defun (rows_embed n) (let ((t 0)) (while '(< t n) '(begin (embed_e (nth TOKS t)) %s"
                    " (nn__buffer__copy mix_in %s %d) (set! t (+ t 1)))) n))" % (spread, row("bmix", MIXH), 2 * MIXH))
        else:
            # the rows' embeddings, then the group's sum of them — every other card's zeros — spread as one card's are
            m.defun("(defun (rows_embed n) (let ((t 0)) (while '(< t n) '(begin (embed_e (nth TOKS t)) (nn__vector__copy e %s) "
                    "(set! t (+ t 1)))) (nn__vector__partials_reduce GROUP erows_e erows_e (* n %d)) %s n))"
                    % (row16("erows_e", H), H, self._rows_spread(0)))
        m.defun("(defun (rows_chunk first n) (begin (sys__node_array__set TP_ROWS 0 first) (sys__node_array__set TP_ROWS 1 n) "
                "(let (%s) (rows_embed n) %s"
                " (nn__buffer__copy (nn__vector__view srows (* (- n 1) %d) %d) streams %d)"
                " (nn__buffer__copy (nn__vector__view bmix (* (- n 1) %d) %d) mixb %d) %s) (type streams)))"
                % (asks, " ".join("(rl%d first n)" % l for l in self.run_layers), MH2, MH2, 2 * MH2, MIXH, MIXH, 2 * MIXH, wait)
                if self.P > 1 else
                "(defun (rows_chunk first n) (begin (rows_embed n) %s"
                " (nn__buffer__copy (nn__vector__view srows (* (- n 1) %d) %d) streams %d)"
                " (nn__buffer__copy (nn__vector__view bmix (* (- n 1) %d) %d) mixb %d) (type streams)))"
                % (" ".join("(rl%d first n)" % l for l in self.run_layers), MH2, MH2, 2 * MH2, MIXH, MIXH, 2 * MIXH))

    def _rows_spread(self, k):
        """Card `k`'s chunk's embeddings (`erows_e`, a row of halves each) into every one of its rows' streams (floats), and
        every row's first mix the one-hot `mix_in` — the rows `0 .. (nth TP_ROWS 1)`."""
        H, MH2, MIXH, n = self.H, 2 * self.MULT * self.H, MIX_BYTES // 2, (lambda name: self.sfx(name, k))
        spread = " ".join("(nn__vector__convert_fp16_fp32 (nn__vector__view %s (* t %d) %d nn__vector__datatype__fp16) "
                          "(nn__vector__view %s (+ (* t %d) %d) %d nn__vector__datatype__fp32))"
                          % (n("erows_e"), H, H, n("srows"), self.MULT * H, j * H, H) for j in range(self.MULT))
        return ("(set! t 0) (while '(< t (nth TP_ROWS 1)) '(begin %s (nn__buffer__copy %s (nn__vector__view %s (* t %d) %d) %d) "
                "(set! t (+ t 1))))" % (spread, n("mix_in"), n("bmix"), MIXH, MIXH, 2 * MIXH))

    def _slice_spread(self, k):
        """Card `k`'s slice's summed embeddings (its `erows_e` part, a row of halves each) into every one of the slice's
        rows' streams (floats), and every row's first mix the one-hot `mix_in` — the rows `0 .. all`."""
        H, MH2, MIXH = self.H, 2 * self.MULT * self.H, MIX_BYTES // 2
        v = lambda name: self.sfx("slice_" + name, k)            # noqa: E731 — the card's bound parts of its slice
        spread = " ".join("(nn__vector__convert_fp16_fp32 (nn__vector__view %s (* t %d) %d nn__vector__datatype__fp16) "
                          "(nn__vector__view %s (+ (* t %d) %d) %d nn__vector__datatype__fp32))"
                          % (v("erows_e"), H, H, v("srows"), self.MULT * H, j * H, H) for j in range(self.MULT))
        return ("(set! t 0) (while '(< t all) '(begin %s (nn__buffer__copy %s (nn__vector__view %s (* t %d) %d) %d) "
                "(set! t (+ t 1))))" % (spread, self.sfx("mix_in", k), v("bmix"), MIXH, MIXH, 2 * MIXH))

    def _tp_slice(self, k):
        """⭐ A SLICE ON CARD `k` PAST THE FIRST (▶ `_rows_procedures`' `rows_slice`), by its own names and its own slice's
        planes — its place and shape in TP_SLICE: the slice's embeddings the group's sum (its zeros, card 0's rows), spread
        into its streams; then every layer as card 0's — each chunk's attention and router, the card's share of the
        layer's routed experts once over all the slice's rows through its own ring (the picks the group's tiers give it,
        nn's RANKS), each chunk's close — every site's output the group's sum, in card 0's order."""
        n, H, MH2, MIXH = (lambda name: self.sfx(name, k)), self.H, 2 * self.MULT * self.H, MIX_BYTES // 2
        v = lambda name: self.sfx("slice_" + name, k)            # noqa: E731 — the card's bound parts of its slice
        part = lambda name, halves: "(nn__vector__view %s (* (* c w) %d) (* n %d))" % (v(name), halves, halves)
        at_row = lambda name, halves: "(nn__vector__view %s (* (+ (* c w) t) %d) %d)" % (v(name), halves, halves)
        HH, K = self.HANDB // 2, self.TOPK
        line = (self.SLICE_ROWS * K + 1) + expert_tier.NOTE_STREAM
        out = ["(nn__vector__zero (nn__vector__view %s 0 (* all %d) nn__vector__datatype__fp16))" % (v("erows_e"), H),
               "(nn__vector__partials_reduce GROUP %s %s (* all %d))" % (v("erows_e"), v("erows_e"), H), self._slice_spread(k)]
        for l in self.run_layers:
            eng = ""
            if l in self.ENGRAM:
                W = self.ENG.width
                eng = ("(set! t 0) (while '(< t n) '(begin (nn__vector__copy %s %s) (ai_deepseek_4__engram %s %s) "
                       "(set! t (+ t 1)))) " % ("(nn__vector__view %s (* (+ (* c w) t) %d) %d nn__vector__datatype__fp16)"
                                                % (v("erows%d" % l), W, W), n("eng%d" % l), at_row("srows", MH2), n("en%d" % l)))
            out.append("(set! c 0) (while '(< c k) '(begin (set! n (if (eq? c (- k 1)) last_n w)) %s"
                       "(ai_deepseek_4__attention_rows %s %s (+ first (* c w)) n %s %s %s GROUP %s) "
                       "(ai_deepseek_4__route_rows %s %s %s n %s %s %s %s) (set! c (+ c 1))))"
                       % (eng, part("srows", MH2), n("at%d" % l), part("amix", MIXH), part("bmix", MIXH), n("awork"), n("tsums"),
                          part("srows", MH2), n("mo%d" % l), part("hands", HH), part("amix", MIXH), part("bmix", MIXH),
                          part("xrows", H), n("awork")))
            out.append("(nn__expert_tier__note %s %s %d all %d %d %d)"
                       % (v("hands"), expert_tier.BINDING, l, self.HANDB, self.HANDB - 8 * K, line))
            out.append("(ai_deepseek_4__experts_rows %s %s %s all %s)" % (v("hands"), n("exs%d" % l), v("rrows"), expert_tier.BINDING))
            out.append("(set! c 0) (while '(< c k) '(begin (set! n (if (eq? c (- k 1)) last_n w)) "
                       "(ai_deepseek_4__close_rows %s %s %s %s n %s %s GROUP %s) (set! c (+ c 1))))"
                       % (part("srows", MH2), n("mo%d" % l), part("xrows", H), part("rrows", H), part("bmix", MIXH), n("awork"),
                          n("tsums")))
        return ("(let ((t 0) (c 0) (n 0) (first (nth TP_SLICE 0)) (k (nth TP_SLICE 1)) (last_n (nth TP_SLICE 2)) "
                "(w (nth TP_SLICE 3)) (all (+ (* (- (nth TP_SLICE 1) 1) (nth TP_SLICE 3)) (nth TP_SLICE 2)))) %s (type %s))"
                % (" ".join(out), n("srows")))

    def _tp_rows(self, k):
        """A chunk's rows on card `k` past the first, by its own names — its place and length in TP_ROWS: the chunk's
        embedding the group's sum (its zeros, card 0's rows), then every layer's rows sites as card 0's, each output the
        group's sum, the routed experts none of its share (card 0 adds the CPU's) — but with an exclusive tier, the routed
        rows of the experts only this card holds, its tier told of the chunk as card 0's is."""
        n, H, MH2 = (lambda name: self.sfx(name, k)), self.H, 2 * self.MULT * self.H
        first, rows = "(nth TP_ROWS 0)", "(nth TP_ROWS 1)"
        out = ["(nn__vector__partials_reduce GROUP %s %s (* %s %d))" % (n("zerows"), n("erows_e"), rows, H), self._rows_spread(k)]
        for l in self.run_layers:
            if l in self.ENGRAM:
                W = self.ENG.width
                out.append("(set! t 0) (while '(< t %s) '(begin (nn__vector__copy (nn__vector__view %s (* t %d) %d nn__vector__datatype__fp16) %s) "
                           "(ai_deepseek_4__engram (nn__vector__view %s (* t %d) %d) %s) (set! t (+ t 1))))"
                           % (rows, n("erows%d" % l), W, W, n("eng%d" % l), n("srows"), MH2, MH2, n("en%d" % l)))
            out.append("(ai_deepseek_4__attention_rows %s %s %s %s %s %s %s GROUP %s)"
                       % (n("srows"), n("at%d" % l), first, rows, n("amix"), n("bmix"), n("awork"), n("tsums")))
            out.append("(ai_deepseek_4__route_rows %s %s %s %s %s %s %s %s)"
                       % (n("srows"), n("mo%d" % l), n("hands"), rows, n("amix"), n("bmix"), n("xrows"), n("awork")))
            routed = n("zrows")
            out.append("(ai_deepseek_4__close_rows %s %s %s %s %s %s %s GROUP %s)"
                       % (n("srows"), n("mo%d" % l), n("xrows"), routed, rows, n("bmix"), n("awork"), n("tsums")))
        return "(let ((t 0)) %s (type %s))" % (" ".join(out), n("srows"))

    def _spread(self, k):
        """Card `k`'s embedding `e` (halves) into every one of its streams (floats)."""
        H, n = self.H, lambda name: self.sfx(name, k)
        return " ".join("(nn__vector__convert_fp16_fp32 %s (nn__vector__view %s %d %d nn__vector__datatype__fp32))"
                        % (n("e"), n("streams"), j * H, H) for j in range(self.MULT))

    # ── seats (NN-155 ④, ▶ `seats` in the setup) ───────────────────────────────────────────────────────────────
    SEATS_MOST = 4
    # ⭐ EVERY SEAT STEPS ON ITS OWN: a seat's position and prompt run on the card's worker in its own view (`step`,
    #   `prefill`), so the session drives each seat from a thread of its own (▶ session's `ALONE`)
    ALONE = True
    SEATS_ON_A_CARD = True              # multi_user "yes" on one card seats two (▶ `with_cards`)
    # multi_user "yes" over several cards a conversation a card, by the option that says so — `cards` is a group's here
    CONVERSATION_A_CARD, CONVERSATION_A_CARD_OPTION = True, "seat_cards"
    TIER_A_CARD = True                  # ...each card a tier of its own for its conversation, the config's or the autotune's (NN-167)
    # what a seat's view binds (▶ `_seat_views`): the names its programs read a conversation by and carry across a step's
    #   end — its streams and the two sites' mixes, the router's hand and picks, the routed sum, the logits its head
    #   leaves, what its chain carries, the CPU's copy of its hand and its routed sum — and every layer's tables over its
    #   own state (▶ `_seat_names_of`). The scratch a step uses and leaves is every seat's (a card's worker runs one step at
    #   a time); a prompt's rows are the card's, under its lock (▶ `prefill`)
    SEAT_FIXED = ("streams", "mixa", "mixb", "hand", "picks", "routed", "logits_h", "HERE", "c_hand", "c_routed",
                  "u", "hu", "e", "hm", "hn", "hnr", "res")

    @property
    def SEAT(self):
        """The seat `on_seat` chose on this thread, 0 where it chose none: each seat's thread steps its own."""
        return getattr(self.__dict__.setdefault("_seat_thread", threading.local()), "seat", 0)

    @SEAT.setter
    def SEAT(self, seat):
        self.__dict__.setdefault("_seat_thread", threading.local()).seat = seat

    @property
    def history(self):
        """The tokens of the conversation on the seat `on_seat` chose, which the n-gram memory hashes (a picture's
        positions -1)."""
        return self._histories[self.SEAT]

    @history.setter
    def history(self, tokens):
        self._histories[self.SEAT] = tokens

    @staticmethod
    def seat_name(name, seat):
        """Seat `seat`'s own name for a buffer, a table or an array: seat 0's is the name itself."""
        return name if seat == 0 else "%s_s%d" % (name, seat)

    @staticmethod
    def view_of(seat):
        """The view seat `seat`'s steps run in (▶ `_seat_views`)."""
        return "names_s%d" % seat

    def _seat_names_of(self):
        """Every name a seat's view binds to that seat's own: SEAT_FIXED, and each layer's attention and MoE tables, its
        n-gram memory's table and the rows it reads."""
        per = [x % l for l in self.run_layers for x in ("at%d", "mo%d")]
        per += [x % l for l in self.run_layers if l in self.ENGRAM for x in ("en%d", "eng%d")]
        per += [n for s in range(1, self.SOCKETS) for n in ("routed%d" % s, self.cn(s, "hand"), self.cn(s, "routed"))]
        return list(self.SEAT_FIXED) + per

    def _seat_names(self, seat, enter):
        """Seat `seat`'s own names bound over the program's — or left again — for its views; thirty-two to a program, as a
        program must fit one heap chunk."""
        m, names = self.m, self._seat_names_of()
        for at in range(0, len(names), 32):
            part = names[at:at + 32]
            if enter:
                text = " ".join("(sys__closure_bindings__add %d '%s %s)" % (m.env, x, self.seat_name(x, seat)) for x in part)
            else:
                text = " ".join("(sys__closure_bindings__remove %d '%s)" % (m.env, x) for x in part)
            m.must("(begin %s (< 0 1))" % text, "seat %d's names" % seat, "sys__value_true")

    def _seat_views(self, card):
        """⭐ A SEAT'S NAMES ARE THE PROGRAM'S OWN: each of card `card`'s seats past its first has its own bound over the
        program's, its two views frozen — `names`, the one the CPU computes its experts in, and `names_s<seat>`, the one
        its steps run in, which holds that `names` — and left again; the card's first seat's are made last, so the
        bindings as they stand, and `names`, are its. A view is a snapshot, which nothing bound after it reaches."""
        for local in reversed(range(self.CARD_SEATS)):
            if local:
                self._seat_names(local, True)
            self.m.closure_starter_bindings("names")
            self.m.closure_starter_bindings(self.view_of(card * self.CARD_SEATS + local))
            if local:
                self._seat_names(local, False)

    def place(self, seat):
        """Seat `seat`'s card (its worker) and its slot there."""
        return divmod(seat, self.CARD_SEATS)

    @contextlib.contextmanager
    def on_seat(self, seat):
        """What runs inside runs on seat `seat`'s conversation — its reset, its prompt, its steps — and on seat 0 after."""
        if not 0 <= seat < self.SEATS:
            raise Refused("seat %r of %d" % (seat, self.SEATS))
        was, self.SEAT = self.SEAT, seat
        try:
            yield self
        finally:
            self.SEAT = was

    def seat_state_regions(self, length, seat):
        """`state_regions` of seat `seat`'s conversation: its slot of every layer's ring and every source's cache."""
        return self.state_regions(length, seat=seat)

    @contextlib.contextmanager
    def _as_card_of(self, seat):
        """What runs inside acts as seat `seat`'s card, and as it did after — a conversation a card's; one card's seats
        are all its own."""
        if self.NC == 1:
            yield
            return
        was = self.m.worker
        self.m.act_as(self.place(seat)[0])
        try:
            yield
        finally:
            self.m.act_as(was)

    def seat_state_read(self, length, seat):
        """`state_read` of seat `seat`'s conversation: its slots, and its tokens, which the n-gram memory hashes."""
        with self._as_card_of(seat):
            return ([self.m.read(at, n) for at, n in self.state_regions(length, seat=seat) if n]
                    + [np.asarray(self._histories[seat][:length], dtype="<i8").tobytes()])

    def seat_state_write(self, length, blobs, seat):
        """`state_write` of seat `seat`'s conversation, as `seat_state_read` read it."""
        *rows, tokens = blobs
        with self._as_card_of(seat):
            for (at, _), blob in zip([r for r in self.state_regions(length, seat=seat) if r[1]], rows):
                self.m.write(at, blob)
        self._histories[seat] = [int(t) for t in np.frombuffer(tokens, dtype="<i8")]

    # ── ④ running ─────────────────────────────────────────────────────────────────────────────────────────────
    def reset(self):
        """A conversation from nothing on the seat `on_seat` chose: every layer's ring to zero (a position reads only the
        rows it has written, so this is for a clean state rather than for the answer)."""
        seat, local = self.SEAT, self.place(self.SEAT)[1]          # the seat, and its slot on its card
        zeros = ["(nn__vector__zero (nn__vector__view %s 0 %d nn__vector__datatype__byte))" % (self.ring(l, local), self.RING_BYTES)
                 for l in self.run_layers]
        zeros += ["(nn__vector__zero (nn__vector__view %s 0 %d nn__vector__datatype__byte))" % (self.cache(l, "c", local),
                                                                                              2 * self.CACHE_ROWS[l] * self.HD)
                  for l in self.CACHE_ROWS]
        if self.SEATS > 1:                               # on the seat's card's worker, in the seat's view
            self._run("(begin %s (type streams))" % " ".join(zeros), "seat %d's reset" % seat)
        else:
            for k in range(self.P):
                self.m.act_as(k)
                self.m.must("(begin %s (type %s))" % (" ".join(zeros), self.sfx("streams", k)), "card %d's reset" % k)
            self.m.act_as(CARD)
        self.history = []

    def engram_rows(self, token, pos):
        """The n-gram memory's rows for `token` at `pos` written into each engram layer's buffer — before the position runs."""
        self.history[pos:] = [token]
        if self.ENG is None:
            return
        ids = self.ENG.ids(self.history, pos)
        rows = self.ENG.all_rows(ids)
        for i, l in enumerate(self.ENG.layers):
            if l in self.ENG_AT:
                row = _half(rows[l])
                if self.SEATS > 1:                       # the seat's own rows, on its card
                    with self._as_card_of(self.SEAT):
                        self.m.write(self.SEAT_AT[("eng%d" % l, self.SEAT)], row)
                    continue
                for k in range(self.P):
                    self.m.act_as(k)
                    self.m.write(self.CB[k]["eng"][l], row)
        self.m.act_as(CARD)

    def layer(self, l, pos):
        """One layer at one position, the streams in and out on the card."""
        self.m.grid("(lay%d %d)" % (l, pos))
        f = self.m.e.sys.fault()
        if f["raised"] != 0:
            self.m.e.sys.fault_clear()
            raise Refused("layer %d at %d raised %s" % (l, pos, f))

    def step(self, token, pos, greedy=True, sample=None):
        if pos >= self.max_context:
            raise Refused("position %d is past the context of %d" % (pos, self.max_context))
        head = sample or ("(head)" if greedy else "(head_logits)")
        if self.SEATS > 1:
            # ⭐ A SEAT'S POSITION, A CHAIN OF STEPS (▶ `_chain_procedures`) on the card's worker in the seat's view
            if sample is not None:
                raise Refused("a seat's token is drawn on the host: its logits, not a sampler on the card")
            self.engram_rows(token, pos)
            value = self._run("(chain_position %d %d %d)" % (token, pos, 1 if greedy else 2),
                              "seat %d's position %d" % (self.SEAT, pos))
            return value if greedy else None
        self.engram_rows(token, pos)
        value = self._run("(begin (position %d %d) %s)" % (token, pos, head), "position %d" % pos)
        return value if greedy or sample else None

    def prefill(self, tokens, first, greedy=True, sample=None, rows=None):
        """`_prefill` — with seats, on the seat `on_seat` chose, under the card's lock: a prompt's rows, their scratch and
        the CPU's copies of them are the card's, one seat's at a time."""
        if self.SEATS == 1:
            return self._prefill(tokens, first, greedy, sample, rows)
        if sample is not None:
            raise Refused("a seat's token is drawn on the host: its logits, not a sampler on the card")
        with self._card_locks[self.place(self.SEAT)[0]]:
            return self._prefill(tokens, first, greedy, sample, rows)

    def _prefill(self, tokens, first, greedy=True, sample=None, rows=None):
        """A prompt from `first`: as rows, `chunk` positions a step (▶ `_rows_procedures`), where the machine has them; else a
        position at a time. The last position's head as `step`'s. A picture's tokens come with `rows` {index in `tokens`:
        its span's row, ▶ vision_ds4.py}: a run of them its own chunks, read with the router's bias for pictures and no
        n-gram memory, as the release reads a picture's span."""
        pictures = rows or {}
        if pictures and not self.VIS:
            raise Refused("this boot reads no pictures: the pack's vision.pkl, picture_pixels, chunk and one card")
        if not self.CHUNK or len(tokens) < 2:
            if pictures:
                raise Refused("a picture goes in with a prompt read as rows")
            out = None
            for i, tok in enumerate(tokens):
                out = self.step(tok, first + i, greedy, sample if i == len(tokens) - 1 else None)
            return out
        if self.T_SLICE is not None and not pictures:
            return self._prefill_streamed(tokens, first, greedy, sample)
        out, at = None, 0
        while at < len(tokens):
            # a chunk is `chunk` positions of text, or of a picture's span, never both
            shown, end = at in pictures, at + 1
            while end < len(tokens) and end - at < self.CHUNK and (end in pictures) == shown:
                end += 1
            last = end == len(tokens)
            out = self._rows(tokens[at:end], first + at, (sample or ("(head)" if greedy else "(head_logits)")) if last else None,
                             [pictures[i] for i in range(at, end)] if shown else None)
            progress.read(end)
            at = end
        return out if greedy or sample else None

    def _prefill_streamed(self, tokens, first, greedy, sample):
        """⭐ A PROMPT READ LAYER-MAJOR (NN-224 — ▶ glm5.py's): a slice of SLICE_CHUNKS chunks at a time, its tokens and its
        n-gram memory's rows written for all of it, then `rows_slice` — every layer once over the slice, its experts on
        the card (▶ `_rows_procedures`). The last slice's head after it."""
        step, span, out = self.CHUNK, self.SLICE_ROWS, None
        for s0 in range(0, len(tokens), span):
            part = tokens[s0:s0 + span]
            k = (len(part) + step - 1) // step
            last = s0 + span >= len(tokens)
            head = (sample or ("(head)" if greedy else "(head_logits)")) if last else None
            out = self._rows(part, first + s0, head, slice_of=(k, len(part) - (k - 1) * step, step))
            progress.read(s0 + len(part))
        return out if greedy or sample else None

    def _rows(self, part, pos, head, pictures=None, slice_of=None):
        """Positions `pos` .. of `part` as one chunk: the n-gram memory's rows of each written for the chunk, the tokens, the
        chunk's program, and `head` after it where it is not None. `pictures`, a row a position: the chunk is a picture's
        span — its rows written over the embeddings, each layer's picture site run, no n-gram memory — and its positions
        dead to the n-gram memory, which hashes no n-gram across them."""
        n = len(part)
        if pos + n > self.max_context:
            raise Refused("positions %d-%d are past the context of %d" % (pos, pos + n - 1, self.max_context))
        self.history[pos:] = [-1] * n if pictures else list(part)
        if self.ENG is not None and not pictures:
            rows = self.ENG.chunk_rows(self.history, pos, n)
            card = self.place(self.SEAT)[0]               # a conversation a card: the seat's card's rows (▶ ERWS_OF)
            if slice_of is not None:                     # a slice's: into its slot, on every card of a group (▶ `_plan`'s SLICE)
                for k in (range(self.P) if self.NC == 1 else [card]):       # a conversation a card's: its card's
                    self.m.act_as(k)
                    for l in rows:
                        self.m.write(self.SLICE_ATS[k] + self.SLICE["erows%d" % l][0], _half(rows[l]))
            for (k, l), at in ({} if slice_of is not None else self.ERWS_OF.get(card, self.ERWS)).items():
                self.m.act_as(k if self.NC == 1 else card)
                self.m.write(at, _half(rows[l]))
            self.m.act_as(CARD)
        text = "(begin %s (sys__node_array__set ROWS_N 0 %d) 0)" % (
            " ".join("(sys__node_array__set TOKS %d %d)" % (i, t) for i, t in enumerate(part)), n)
        if self.SEATS > 1:                               # on the card's worker, beside the other seats' steps
            self._run(text, "the chunk's tokens")
        else:
            self.m.must(text, "the chunk's tokens")
        if pictures:
            self._run("(begin (rows_embed %d) 0)" % n, "the picture's chunk embedded")
            block = np.repeat(np.asarray(pictures, dtype=np.float32)[:, None, :], self.MULT, axis=1)
            self.m.write(self.SROWS_AT, np.ascontiguousarray(block, dtype="<f4").tobytes())
            return self._run("(begin (rows_pictures %d %d) %s)" % (pos, n, head or "0"), "positions %d-%d" % (pos, pos + n - 1))
        if slice_of is not None:                       # a streamed slice: `k` chunks of `w`, the last `last_n` long
            k, last_n, w = slice_of
            return self._run("(begin (rows_slice %d %d %d %d) %s)" % (pos, k, last_n, w, head or "0"),
                             "positions %d-%d, streamed" % (pos, pos + n - 1))
        return self._run("(begin (rows_chunk %d %d) %s)" % (pos, n, head or "0"), "positions %d-%d" % (pos, pos + n - 1))

    # ── pictures: the vision tower on the card ─────────────────────────────────────────────────────────────────
    def _vision_plan(self):
        """Where the tower's planes go, and its scratch's: a collection each, after the model's. Every record of vision.pkl
        is a plane as the pack keeps it — a matrix's codes and its scales, a vector's halves — but the patch embedding,
        decoded into a matrix of halves (1024 rows of 588), and the span's three learned rows, kept on the host."""
        from .vision import decoded
        vc = self.VC
        rec = self.VREC_ALL = pickle.load(open(os.path.join(self.folder.path, "vision.pkl"), "rb"))
        H, I, P, R = vc["hidden_size"], vc["intermediate_size"], vc["patch_size"], vc["downsample_ratio"]
        self.VREC, self.D_VIS, at = {}, {}, 0

        def place(name, nbytes, d=16):
            nonlocal at
            self.VREC[name] = (at, nbytes)
            self.D_VIS[name] = d
            at += (nbytes + 255) // 256 * 256
        for name in sorted(k for k in rec if k != "__signs__" and not k.startswith("image_")):
            r = rec[name]
            if name.startswith("bias_vl_mtp."):
                continue                                       # the MTP layers read no picture here
            if name == "vision.patch_embed.proj.weight":
                place(name, 2 * int(np.prod(r["original_shape"])))
                continue
            d = int(r["d"])
            place(name, len(np.asarray(r["vbr_data"]).tobytes()), d)
            if d != 16:
                place(name + ":lut", 2 * int(r["rows"]))
        self.VPLAN = NL.SlotPlan(at, 0, 0, 256)               # every plane in the up half (nn takes no empty half)
        # the most patches a picture is made into: its tokens' grid at most `max_image_tokens` less 3 blocks (a row's
        #   newline, the span's two ends) of R x R patches — or what `picture_pixels` makes room for, and its tokens then
        #   fewer
        most = int(vc["max_image_tokens"])
        self.VIS_ROWS = min(R * R * (most - 3), self.PICTURE_PIXELS // (P * P))
        self.VIS_TOKENS = min(most, self.VIS_ROWS // (R * R) + 3)
        if self.VIS_TOKENS < 4:
            raise Refused("picture_pixels %d holds no block of %d x %d patches" % (self.PICTURE_PIXELS, R, R))
        self.VIS_CHUNK = 1024                                  # the MLPs' rows a step
        n, hd, blocks = self.VIS_ROWS, H // vc["num_attention_heads"], self.VIS_TOKENS - 3
        K, step = R * R * H, min(self.VIS_CHUNK, n)
        pairs = lambda rows: (8 * rows + 255) & ~255
        # ▶ ai_deepseek_4's `vision_block` and `vision_tail`: their scratch, one after the other in the same room
        block = pairs(n) + 2 * (n * H + max(n * H, step * I) + 3 * n * H + 2 * step * I + 2 * step * I + step * H) + 4 * n * hd
        tail = pairs(blocks) + 2 * (n * H + 2 * max(blocks * K, blocks * self.H) + blocks * self.H)
        self.VSCR, at = {}, 0
        for name, nbytes in (("x", 2 * n * H), ("pix", 2 * n * 3 * P * P), ("rc", 8 * n), ("out", 2 * blocks * self.H),
                             ("scratch", max(block, tail, pairs(n)))):
            self.VSCR[name] = (at, nbytes)
            at += (nbytes + 255) // 256 * 256
        self.VSPLAN = NL.SlotPlan(at, 0, 0, 256)
        self.T_VIS = max(t for t, _, _ in self.COLLECTIONS[0]) + 1
        self.T_VSCR = self.T_VIS + 1
        self.COLLECTIONS[0] += [(self.T_VIS, self.VPLAN, 1), (self.T_VSCR, self.VSPLAN, 1)]
        self.ARENAS[0] += self.VPLAN.slot_bytes + self.VSPLAN.slot_bytes
        self.collections, self.arena = self.COLLECTIONS[0], self.ARENAS[0]
        self.VIS_MARKS = {k: decoded(rec[k]).astype(np.float32) for k in ("image_start", "image_end", "image_newline")}

    def _vision_load(self, loader):
        """The tower's planes into its slot, the records let go of once they are there; the scratch's slot reserved."""
        from .vision import decoded
        rec = self.VREC_ALL
        loader.layer_width(0, self.T_VIS, 1)
        self.VIS_AT = loader.reserve(self.T_VIS)
        put = lambda name, data: loader.write(self.VIS_AT + self.VREC[name][0], data)
        for name in self.VREC:
            if name.endswith(":lut"):
                continue
            r = rec[name]
            if self.D_VIS[name] == 16:
                put(name, decoded(r).astype("<f2").tobytes())
            else:
                put(name, np.asarray(r["vbr_data"]).tobytes())
                put(name + ":lut", np.asarray(r["vbr_lut"]).astype("<f2").tobytes())
        loader.assign(0, self.T_VIS, 0, self.VIS_AT)
        loader.layer_width(0, self.T_VSCR, 1)
        self.VSCR_AT = loader.reserve(self.T_VSCR)
        loader.assign(0, self.T_VSCR, 0, self.VSCR_AT)
        self.VREC_ALL = None

    def _vplane(self, name):
        at, nbytes = self.VREC[name]
        return "(nn__element_cache__view 0 %d 0 %d %d)" % (self.T_VIS, at, nbytes)

    def _vision_tables(self):
        """The tower's tables — the embedding's, a block's each, the tail's — and the scratch's planes."""
        m, vc = self.m, self.VC
        H, heads, eps = vc["hidden_size"], vc["num_attention_heads"], 1e-6        # the release's RMSNorm
        w = self._vplane
        sp = lambda name: "(nn__element_cache__view 0 %d 0 %d %d)" % ((self.T_VSCR,) + self.VSCR[name])
        d = lambda name: int(self.D_VIS[name])
        # a matrix's codes and scales; at 16 bits the scales' cell is not read, and the codes stand in
        pair = lambda x: [w(x), w(x + ":lut") if d(x) != 16 else w(x)]
        m.table("DVE", pair("vision.patch_embed.proj.weight") + [w("vision.patch_embed.proj.bias"), sp("scratch"), H,
                                                                 3 * vc["patch_size"] ** 2, 16])
        for i in range(vc["num_hidden_layers"]):
            p = "vision.blocks.%d." % i
            m.table("DVB%d" % i, [w(p + "norm1.weight")] + pair(p + "attn.wqkv.weight") + [w(p + "attn.wqkv.bias")]
                    + pair(p + "attn.wo.weight") + [w(p + "attn.wo.bias"), w(p + "norm2.weight")]
                    + pair(p + "mlp.w1.weight") + pair(p + "mlp.w2.weight") + ["signs", sp("scratch"),
                       H, heads, H // heads, vc["intermediate_size"], d(p + "attn.wqkv.weight"), d(p + "attn.wo.weight"),
                       d(p + "mlp.w1.weight"), d(p + "mlp.w2.weight"), int(vc.get("rope_theta", 10000)), self.VIS_CHUNK, eps])
        m.table("DVT", [w("vision.norm.weight")] + pair("aligner.w1.weight") + [w("aligner.w1.bias")]
                + pair("aligner.w2.weight") + [w("aligner.w2.bias"), "signs", sp("scratch"),
                   H, vc["downsample_ratio"], self.H, d("aligner.w1.weight"), d("aligner.w2.weight"), eps])
        self.VPLANES = {k: sp(k) for k in ("x", "pix", "rc", "out")}

    def vision_rows(self, patches, gh, gw, blocks=None):
        """A picture's `gh` x `gw` patches (a row of 588 a patch, in reading order) through the tower on the card; the
        aligner's rows (a block of R x R patches a row, in reading order, float32) out — or, given `blocks`, the patches'
        residual after that many blocks (a check's stage)."""
        n, vc = gh * gw, self.VC
        if n > self.VIS_ROWS or len(patches) != n:
            raise Refused("%d patches, and this boot holds %d (picture_pixels %d)" % (n, self.VIS_ROWS, self.PICTURE_PIXELS))
        R = vc["downsample_ratio"]
        m, base, P = self.m, self.VSCR_AT, self.VPLANES
        rc = np.stack(np.divmod(np.arange(n), gw), axis=1)
        m.write(base + self.VSCR["pix"][0], np.ascontiguousarray(patches, dtype="<f2").tobytes())
        m.write(base + self.VSCR["rc"][0], np.ascontiguousarray(rc, dtype="<u4").tobytes())
        depth = vc["num_hidden_layers"] if blocks is None else blocks
        words = (["(ai_deepseek_4__vision_embed %s DVE %d %s)" % (P["pix"], n, P["x"])]
                 + ["(ai_deepseek_4__vision_block %s %s DVB%d %d)" % (P["x"], P["rc"], i, n) for i in range(depth)]
                 + (["(ai_deepseek_4__vision_tail %s DVT %d %d %s)" % (P["x"], gh, gw, P["out"])] if blocks is None else []))
        for word in words:
            # a word's answer is its out plane, or the error that says why it did not run
            if m.must("(type %s)" % word, "the tower's word %s" % word.split()[0][1:]) == m.K["sys__error"]:
                raise Refused("the tower's word %s answered an error" % word.split()[0][1:])
        if blocks is not None:
            return np.frombuffer(m.read(base + self.VSCR["x"][0], n * vc["hidden_size"] * 2), dtype="<f2").reshape(n, -1).astype(np.float32)
        tokens = -(-gh // R) * -(-gw // R)
        return np.frombuffer(m.read(base + self.VSCR["out"][0], tokens * self.H * 2), dtype="<f2").reshape(tokens, -1).astype(np.float32)

    def vision(self):
        """The model's vision tower (▶ `vision_ds4.DeepSeekVision`), on the card where the boot put it there."""
        if not self.VIS:
            raise Refused("this boot reads no pictures: the pack's vision.pkl, picture_pixels, chunk, layer 0 and one card")
        if getattr(self, "_vision", None) is None:
            from .vision_ds4 import DeepSeekVision
            self._vision = DeepSeekVision(self)
        return self._vision

    # ── a pipeline stage: this machine's layers, the streams and the last site's mix crossing between stages ─────────
    def forward(self, pos, token=None, x=None, mix=None, head=False):
        """One position through this stage's layers: the token embedded (the first stage) or what the stage before handed on
        (`x`), then the next token (the last stage) or what to hand on. ⭐ WHAT CROSSES BETWEEN STAGES IS ONE BLOB — the
        streams (MULT·H floats), the mix the stage before ended on (MIX_BYTES) and the position's token (8 bytes), which the
        n-gram memory hashes — so a ring (▶ `pipeline`) carries it as any model's residual. `x` and `mix` apart are taken
        too. A stage holds one conversation: seats 1."""
        if self.SEATS > 1:
            raise Refused("a stage of a pipeline holds one conversation: seats 1")
        m, SB = self.m, self.MULT * self.H * 4
        if x is not None and mix is None:
            x, mix, given = x[:SB], x[SB:SB + MIX_BYTES], int(np.frombuffer(x[SB + MIX_BYTES:SB + MIX_BYTES + 8], "<i8")[0])
            token = given if token is None else token
        if token is None:
            raise Refused("position %d: no token, and none came with the streams" % pos)
        self.engram_rows(token, pos)
        if x is None:
            m.grid("(begin (position %d %d) (type streams))" % (token, pos))
        else:
            for k in range(self.P):          # every card of the group starts from the streams and the mix that came across
                m.act_as(k)
                m.write(self.CB[k]["streams"], x)
                m.write(self.CB[k]["mix_in"], mix)
            m.act_as(CARD)
            m.grid("(begin (layers %d) (type streams))" % pos)
        if head:
            return m.must(head if isinstance(head, str) else "(head)", "the head at %d" % pos)
        return m.read(self.STREAMS_AT, SB) + m.read(self.MIXB_AT, MIX_BYTES) + np.array([token], "<i8").tobytes()

    def _run(self, text, what):
        """A program's answer, run with every worker standing — it hands the CPU work. With seats, on the card's worker in the
        view of the seat `on_seat` chose (▶ `_seat_views`), beside the other seats' steps — inline (NN-159): a seat's
        program keeps the card's scratch between its verbs, so no slice gives its worker to another seat's step in the
        middle of it, nor does a wait park it there (▶ sys's `sys__scheduler__compute_inline`)."""
        if self.SEATS > 1:
            kind, value = self.m.run_in(self.place(self.SEAT)[0], "(sys__scheduler__compute_inline '%s)" % text,
                                        view=self.view_of(self.SEAT))
            if kind == self.m.K["sys__error"]:
                raise EngineError("%s did not run on seat %d: %s" % (what, self.SEAT, value))
            return value
        return self.m.grid(text)[1]

    def logits(self, seat=None):
        """The logits a head left — seat `seat`'s, the seat `on_seat` chose's by default."""
        seat = self.SEAT if seat is None else seat
        with self._as_card_of(seat):
            got = self.m.read(self.SEAT_AT[("logits_h", seat)], self.VOCAB * 2)
        return np.frombuffer(got, dtype="<f2").astype(np.float32)

    def read(self, name, n):
        """`n` halves of a buffer, by name — the card's, or the CPU's for a `c_` one, read as that worker."""
        if name.startswith("c_") or (name.startswith("c") and name[1:2].isdigit()):
            self.m.act_as(self.CPU + (int(name[1:name.index("_")]) if name[1:2].isdigit() else 0))
        try:
            return np.frombuffer(self.m.read(self.at[name], n * 2), dtype="<f2").astype(np.float64)
        finally:
            self.m.act_as(CARD)

    # ── a conversation's state: put away and brought back (▶ session.py's `_state_read` / `_state_write`) ─────────
    def state_regions(self, length, where=None, card=0, seat=0):
        """(address, bytes) on card `card` of everything a conversation of `length` positions has written there that a
        later position reads: each layer's window ring, its rows written so far — and each source layer's compressed
        latents and their index keys to its last whole group, and its partial group's ring whole. A position reads only
        rows it has written, so what lies past them is no one's. `where` (a table of zeros) answers the sizes before the
        boot. Every card of a group holds the same, each in its own slots; with seats, seat `seat`'s slots."""
        ring = (lambda l: 0) if where is not None else (lambda l: self.ring_seats[seat][(card, l)])
        cache = (lambda l: 0) if where is not None else (lambda l: self.cache_seats[seat][(card, l)])
        out = [(ring(l) + self.RPLAN.at_up_data, min(length, self.W) * self.HD * 2) for l in self.run_layers]
        for s in sorted(self.CACHE_ROWS):
            _, p, keys = self.cache_plan(s)
            at, n = cache(s) + p.at_up_data, length // self.RATIO[s]
            out += [(at, n * self.HD * 2), (at + keys, n * self.ID * 2), (cache(s) + p.at_down_data, 2 * self.RATIO[s] * self.HD * 2)]
        return out

    def state_read(self, length):
        """A conversation's state off the card, as `state_regions` lays it out — card 0's, which every card of a group
        holds the same — and its tokens, which the n-gram memory hashes at the positions after it."""
        self.m.act_as(CARD)
        return ([self.m.read(at, n) for at, n in self.state_regions(length) if n]
                + [np.asarray(self.history[:length], dtype="<i8").tobytes()])

    def state_write(self, length, blobs):
        """A conversation's state, as `state_read` read it, written back — onto every card of a group — and its tokens."""
        *rows, tokens = blobs
        for k in range(self.P):
            self.m.act_as(k)
            for (at, _), blob in zip([r for r in self.state_regions(length, card=k) if r[1]], rows):
                self.m.write(at, blob)
        self.m.act_as(CARD)
        self.history = [int(t) for t in np.frombuffer(tokens, dtype="<i8")]

    def streams(self):
        return np.frombuffer(self.m.read(self.STREAMS_AT, self.MULT * self.H * 4), dtype="<f4").copy()

    def set_streams(self, a):
        self.m.write(self.STREAMS_AT, np.asarray(a, dtype="<f4").reshape(-1).tobytes())

    def mix(self, which):
        """A site's mix as floats: `pre`, `post`, then `comb` (▶ AI_DEEPSEEK_4__MIX_BYTES) — `a` the attention's, `b` the MoE's."""
        at = self.MIXA_AT if which == "a" else self.MIXB_AT
        return np.frombuffer(self.m.read(at, MIX_BYTES), dtype="<f4").astype(np.float64)

    # ── LoRAs: a mask chosen at boot, or none (▶ `_mask_layout`) ──────────────────────────────────────────────
    def load_lora(self, name):
        """The LoRA a conversation runs under: the one booted, which is all this model swaps to. Answers the seconds taken."""
        if name == self.active_lora:
            return 0.0
        if self.b.mask is not None:
            # ⛳ a mask is chosen at boot: its cells are in the tables the procedures were written over
            raise Refused("a mask is chosen at boot, not swapped: boot the folder with lora %r" % (name,))
        raise Refused("DeepSeek-V4.1 takes a LoRA only as a mask, chosen at boot")

    def unload_lora(self):
        if self.active_lora is not None:
            raise Refused("a mask is chosen at boot, not taken off: boot the folder without it")

    def lora_identity(self):
        if self.active_lora is None:
            return None
        return dict(name=self.b.lora["name"], weights=self.b.lora["adapter"]["weights_sha"])

    def _ensure(self, name):
        """The LoRA `name` known, as a conversation adopted from disk asks (▶ `session.adopt`): the booted mask only."""
        if name != self.active_lora:
            raise Refused("this model runs the LoRA %r, chosen at boot, not %r" % (self.active_lora, name))
        self._lora_cache.setdefault(name, dict(ident=self.lora_identity()))


def socket_shares(folder, sockets, layers=None):
    """Where a boot over `sockets` sockets reads its routed experts as files, a socket's share each (▶ `experts_file`, as
    `_cache_experts` hands it): a part's slot plan (`SPLANS`), the layers the run holds and the model's, the experts a
    layer, a part's pieces out of a layer's blob and their places in it — for `experts_split`, which writes
    the files ahead of a boot and puts the pack back together from them. Each socket's inner rows whole rotation blocks,
    the last socket the rest (2,304: 1,024 and 1,280)."""
    c, b = folder.config, folder.bundle
    n, MINTER = c["num_hidden_layers"], c["moe_intermediate_size"]
    run = list(range(n)) if layers is None else list(layers)
    each = 512 * ((MINTER // 512) // sockets)
    if not each:
        raise Refused("an expert's inner width %d has no whole rotation block for each of %d sockets" % (MINTER, sockets))
    parts = [(s * each, each if s < sockets - 1 else MINTER - s * each) for s in range(sockets)]
    gr, dn = (b.record(run[0], EXPERT % (0, w)) for w in ("gate", "down"))
    if any(dn.row_bytes * w % MINTER for _, w in parts):
        raise Refused("a socket's part of the down rows does not end on a byte")
    plans = ([NL.SlotPlan(2 * MINTER * gr.row_bytes, 2 * MINTER * 2, dn.rows * dn.row_bytes, dn.rows * 2)] if sockets == 1 else
             [NL.SlotPlan(2 * w * gr.row_bytes, 2 * w * 2, dn.rows * (dn.row_bytes * w // MINTER), dn.rows * 2) for _, w in parts])
    rec = lambda l, x: [b.record(l, EXPERT % (x, w)) for w in ("gate", "up", "down")]
    return dict(plan=plans, layers=run, all_layers=list(range(n)), experts=c["n_routed_experts"],
                pieces=lambda view, l, x, s: expert_tier.part_pieces_at(view, *rec(l, x), plans[s], parts[s][0], parts[s][1], MINTER),
                places=lambda l, x, s: expert_tier.part_places_at(*rec(l, x), plans[s], parts[s][0], parts[s][1], MINTER))
