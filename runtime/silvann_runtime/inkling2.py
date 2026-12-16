"""INKLING 2 (`inkling2_loop_text`) — 24 layers of weights of which the middle twelve run three times, an attention whose
position is a bias a distance with a sink in its softmax, 128 experts of which a position takes 8 — the matrices on the
card, the routed experts on the CPU through the model's own verb (ai_thinkingmachines__inkling_2's) (NN-207).

⛳ THE PROGRAM IS nn's WORDS (▶ src/docs/design/pending/inkling2_mini.md, "Stage 3"): `lisp/inkling2.lisp`, a position at
a time, its arithmetic `scripts/inkling2_reference.py`'s. This class makes what the program reads — the collections, the
load, the buffers, the tables, the names (`_bindings`).

A conversation's STATE is, for each of the 48 applications of a layer, its keys and values and the three inputs before
the next position of its four short convolutions. A sliding layer's keys and values are a ring of its window's 1,024
positions, the same size whatever the context; a full layer's are a row a position — 8 applications, 32 KB a position.
The position bias's table is laid a row a distance for the program's `score` (▶ `_made`), and past position 8,191 a full
layer's scale is read from a half a position.

Answers on the card (`generate`, ▶ generate.py) and the card's sampler (▶ sampling.py), as the other families'.
"""
import math
import os
import pickle

import numpy as np

from . import experts_file, expert_tier, progress, sampling
from .generate import GENERATE_MOST, STOPS_MOST, Generates
from .machine import CPU_FAMILIES, OPENCL1_FAMILIES, OPENCL_FAMILIES
from .model_folder import NL, NoRoom, Refused
from .qwen4_exp import Qwen4Exp as _Sizes          # its buffer classes' arithmetic (`_classes`, `_pools`)

import nn_unpack_model as NU      # noqa: E402  (python/ on the path, as model_folder puts it)

GU, DN = NL.GATE_UP, NL.DOWN
CARD, CPU = 0, 1
ARCHITECTURES = ("inkling2_loop_text",)


def _half(a):
    return np.asarray(a, dtype="<f2").tobytes()


PROJECTIONS = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
               "self_attn.gate_attn.weight", "self_attn.wr_du.weight", "self_attn.attn_sink_proj.weight", "mlp.gate.weight")
VECTORS = ("self_attn.q_l2_clip.scale", "self_attn.rel_l2_clip.scale", "mlp_norm.weight", "mlp.gate.bias")
SLIDING = ("attn_norm.weight",)
FULL = ("q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight",
        "self_attn.k_sconv.weight_proj", "self_attn.v_sconv.weight_proj")
CONTROLLERS = tuple("controllers.%s.%s" % (w, p) for w in ("attn", "k", "v", "mlp")
                    for p in ("down_weight", "forget_weight", "gain_weight"))
# Matrices that read one vector, laid one after another in one slot — codes after codes, scales after scales — so the
# verbs take them in one product (▶ the package's contracts/objects/layer.cuh): the attention's over the query's input,
# the key's and the value's last since they read it only where theirs is the query's; a message gate's forget and gain.
# A layer whose members are not all there, or not all at one width, loads them one a slot.
JOINED = {"self_attn.query_input_products": ("self_attn.q_proj.weight", "self_attn.wr_du.weight",
                                             "self_attn.attn_sink_proj.weight", "self_attn.gate_attn.weight",
                                             "self_attn.k_proj.weight", "self_attn.v_proj.weight")}
JOINED.update({"controllers.%s.forget_gain" % w: ("controllers.%s.forget_weight" % w, "controllers.%s.gain_weight" % w)
               for w in ("attn", "k", "v", "mlp")})

# The three tables the model's verbs read — ▶ src/packages/ai_thinkingmachines__inkling_2/contracts/objects/layer.cuh:
# a layer's is its 22 matrices' buffers (codes, then row scales), its vectors and tables, then the matrices' widths and
# what kind of layer it is; a cell the layer has no use for holds any buffer.
LAYER_MATRICES, LAYER_CELLS = 22, 87
APPLICATION_CELLS = ("keys_%d", "values_%d", "key_history_%d", "value_history_%d", "attention_history_%d",
                     "experts_history_%d")
WORK_BUFFERS = ("stream", "states", "pass_states", "messages", "handed_input", "residual", "inputs", "attention_answer",
                "attention_convolved", "experts_mix", "scores", "bias", "mix_scores", "signs", "ones", "POSITION_SCALE",
                "work_scratch")
CONVOLUTIONS = (("key", "self_attn.k_sconv."), ("value", "self_attn.v_sconv."), ("attention", "attn_sconv."),
                ("experts", "mlp_sconv."))
# A prompt read as rows (▶ the package's layer.cuh, "A chunk"): the chunk's work table, laid as WORK — its buffers that
# hold a row a position the chunk's, the others a position's, the same as WORK's.
WORK_ROWS_BUFFERS = ("stream_rows", "states_rows", "pass_states_rows", "messages_rows", "handed_inputs", "residual_rows", "inputs",
                     "answer_rows", "attention_convolved", "experts_mix", "scores_rows", "bias", "mix_scores", "signs", "ones",
                     "POSITION_SCALE", "rows_scratch")
ROWS_MAX, STATES_ROWS = 256, 5         # the package's ROWS_MAX and STATES__ROWS
SLICE_ROWS_MAX = 16384                 # the package's SLICE_ROWS_MAX: a slice's rows the experts verb takes at once
# a slice's parts (▶ `_plan`'s SLICE) that stand for WORK_ROWS's buffers, chunk by chunk
SLICE_OF_ROWS = dict(stream_rows="stream", states_rows="states", pass_states_rows="pass_states",
                     messages_rows="messages", handed_inputs="handed_inputs", residual_rows="residual", answer_rows="answer")
SLICE_PARTS = ("stream", "loop_start", "states", "pass_states", "handed_inputs", "routed")   # the slice's parts the program reads whole



# the buffers the boot leaves untyped (▶ `_buffers`): the signs, the fp32 scores and mixes, and the scratch
RAW_BUFFERS = frozenset(("signs", "ones512", "res", "mix_scores", "bias", "scores", "work_scratch", "experts_scratch",
                         "rows_scratch", "scores_rows"))

class Inkling2(Generates):
    PROGRAM = ("inkling2", "inkling2_tp", "inkling2_cpu", "sampling", "generate")   # the pack's lisp/ files (▶ `ModelFolder.program`)
    BINDINGS = 1024
    SAMPLES_ON_CARD = True          # `head_sample` — ▶ `sampling`
    # what its process holds beside its experts in RAM, for the autotune's RAM rule (▶ `experts_file.own_beside`):
    #   `MEASURED` the precision 2026-12-02 (measurements/2026-12-02_cpu_pool_spares_precision.md ⑤, an RTX 5060 Ti, the
    #   experts in RAM, 16 – 13 GiB cgroups): the load and run's peak of anonymous memory 12.5 GB with the experts' 11.44
    #   GiB, ~0.8 GB beside them — against `OWN`'s 2 GiB, which kept auto from RAM below 15.5 GiB where 13 runs it
    HOST_OWN = 1 << 30

    @staticmethod
    def longest_context(config):
        """The longest conversation this program holds: the model's own."""
        return int(config.get("text_config", config).get("model_max_length", 1024))

    def __init__(self, folder, machine, max_context=1024, experts_from="auto", experts_dir=None, experts_ram_gb=None,
                 experts_int8=None, experts_on=None, embed_on="auto", prompt_rows=ROWS_MAX, card_experts_gb=0,
                 card_line=None, card_landing=1, lend_cache=True, tensor_parallel=1, kv="tiered", tiers=None, stream=False,
                 experts_sockets=1, experts_arithmetic=None):
        if folder.architecture not in ARCHITECTURES:
            raise Refused("%s is a %r model, not one of %s" % (folder.path, folder.architecture, ARCHITECTURES))
        c, b = folder.config, folder.bundle
        self.folder, self.m, self.b = folder, machine, b
        self.H, self.LAYERS = c["hidden_size"], c["num_hidden_layers"]
        self.QH, self.KVH, self.AD = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.DREL, self.EXTENT, self.WINDOW = c["d_rel"], c["rel_extent"], c["sliding_window_size"]
        self.CONV_K, self.BLOCK = c["sconv_kernel_size"], c["n_layers_per_attn_res_block"]
        loop = c["loop_config"]
        self.LOOP_FROM, self.LOOP_TO, self.PASSES, self.RANK = loop["core_start"], loop["core_end"], loop["num_passes"], loop["gate_rank"]
        self.EXPERTS, self.TOPK, self.INTER = c["n_routed_experts"], c["num_experts_per_tok"], c["intermediate_size"]
        self.EPSILON, self.VOCAB = float(c["rms_norm_eps"]), int(c["unpadded_vocab_size"])
        self.FULL = [l for l in range(self.LAYERS) if l not in c["local_layer_ids"]]
        if max_context > int(c["model_max_length"]):
            raise Refused("max_context %d is past the model's own %d" % (max_context, c["model_max_length"]))
        if self.EXTENT != self.WINDOW:
            raise Refused("a sliding layer's window (%d) is not the position bias's extent (%d): this program reads one "
                          "ring by one table" % (self.WINDOW, self.EXTENT))
        self.TAU_ALPHA, self.TAU_FLOOR = float(c["log_scaling_alpha"]), int(c["log_scaling_n_floor"])
        if c.get("n_shared_experts") or loop.get("is_varloop") or self.CONV_K != 4 or self.PASSES != 3 \
                or (self.LOOP_TO - self.LOOP_FROM) % self.BLOCK or self.LOOP_FROM % self.BLOCK:
            raise Refused("a shape of Inkling 2 this program was not written for (a shared expert, a loop of varying "
                          "passes, another kernel, or a loop that does not begin and end on a block)")
        self.max_context = max_context
        self.GATE_CAP, self.UP_CAP = float(c["mlp_gate_softcap"]), float(c["mlp_up_softcap"])
        self.ROUTE_SCALE, self.LOGIT_CAP = float(c["route_scale"]), float(c["final_logit_softcapping"])
        self.QK_CLIP, self.REL_CLIP = float(c["qk_l2_clip_threshold"]), float(c["rel_l2_clip_threshold"])
        self.run_layers = list(range(self.LAYERS))
        # an application of a layer: layers before the loop once, the loop's a pass each, the layers after once
        span = self.LOOP_TO - self.LOOP_FROM
        self.APPLICATIONS = self.LOOP_FROM + self.PASSES * span + (self.LAYERS - self.LOOP_TO)
        self.global_ = pickle.load(open(os.path.join(folder.path, "global.pkl"), "rb"))
        self.MOE = True                            # routed experts: what the boot's setup places (▶ autotune)
        # ⭐ WHERE THE ROUTED EXPERTS ARE (`experts_on`): "cpu" — in the CPU worker's memory (or a file's, `experts_from`),
        #   a layer's handed it by the card; "card" — every expert on the card beside the matrices, the whole model there,
        #   the card running the model's experts verb itself (12.3 GB of them at 4 bits: a 16 GB card's). Unnamed, the
        #   CPU's on one card and the cards' over a group (▶ `tensor_parallel`, below).
        P = tensor_parallel
        if not isinstance(P, int) or isinstance(P, bool) or P < 1:
            raise Refused("tensor_parallel is a number of cards, 1 or more, not %r" % (tensor_parallel,))
        if experts_on is None:
            experts_on = "card" if P > 1 else "cpu"
        if experts_on not in ("cpu", "card"):
            raise Refused("experts_on is \"cpu\" or \"card\", not %r" % (experts_on,))
        self.EXPERTS_ON = experts_on
        # ⭐ THE EXPERTS' ARITHMETIC, ONE FOR THE MACHINE (▶ `experts_file.arithmetic`, NN-272): A — x in int8 with one scale
        #   a vector, a row one integer — or exact, by where the experts run: the CPU's (`experts_on` "cpu") beside a card's
        #   tier (`card_experts_gb`) mixed — A where the card's family answers A's doors; the CPU's alone A where its family
        #   prefers it; the card's (`experts_on` "card", a group's cards) exact. `experts_int8` true A on every side whose
        #   family answers A's doors, false exact. The table's cell: 0 exact, 1 int8 a block of 32, 3 A, 4 A with each pick's
        #   product apart (▶ EXPERTS_APART) — and, for a comparison, `experts_arithmetic` names exact, int8, x in int16
        #   ("int16", 2) or A ("int8_vector").
        tier = float(card_experts_gb or 0)
        if experts_arithmetic not in (None, "exact", "int8", "int16", "int8_vector"):
            raise Refused("experts_arithmetic is \"exact\", \"int8\", \"int16\" or \"int8_vector\", not %r" % (experts_arithmetic,))
        if experts_arithmetic is None:
            a = experts_file.arithmetic(experts_int8, machine, cpu=experts_on == "cpu",
                                        card=experts_on == "card" or tier > 0) == "a"
            self.CPU_CELL = 3 if a and experts_on == "cpu" else 0
            self.CARD_CELL = 3 if a and machine.silicon in experts_file.A_FAMILIES else 0
        elif experts_arithmetic == "int8":
            self.CPU_CELL = 1
            self.CARD_CELL = 1 if machine.silicon in experts_file.INT8_CARD_FAMILIES else 0
        else:
            self.CPU_CELL = self.CARD_CELL = {"exact": 0, "int16": 2, "int8_vector": 3}[experts_arithmetic]
        # whether any side's experts compute in integers — the two forms' bound reads it (▶ test/two_forms.py)
        self.EXPERTS_INT8 = self.CPU_CELL != 0 or self.CARD_CELL != 0
        # ⭐ OVER SEVERAL CARDS (`tensor_parallel`, ⚖ 2026-11-27 *"add tensor parallelism to inkling then"* — its experts
        #   split across the cards): each card its share of every layer's heads — its query heads' rows of the attention's
        #   products, the key and value heads they read with their cache and their short convolutions, those heads'
        #   columns of the output — and its range of the experts; the group's reduce adds the cards' attention answers and
        #   their experts' sums, and every card runs the rest of a layer whole (▶ lisp/inkling2_tp.lisp, the package's
        #   contracts/objects/layer.cuh). A card's heads' columns of the output are whole blocks of the rotation's 512, so
        #   the 24 heads split over two cards. A group's conversation is put away as its tokens (`PARKS`). `MEASURED` node03,
        #   two MI50s: against HF as one card, the prompt 186 positions/s against 169, a token 36.1 tokens/s against
        #   40.3–41.2 (measurements/2026-11-27_inkling2_tensor_parallel_node03.md).
        self.CARDS, self.GROUP, self.CPU, self.PARKS = P, 0, P, P == 1
        if P > 1:
            if experts_on != "card":
                raise Refused("Inkling 2 over %d cards holds its experts on them, a share each: experts_from 'card'" % P)
            if self.QH % P or self.KVH % P or self.QH // P * self.AD % 512 or self.EXPERTS % P:
                raise Refused("Inkling 2's %d heads, %d key and value heads and %d experts split over 2 cards, not %d: a "
                              "card's heads' columns of the output are whole blocks of 512"
                              % (self.QH, self.KVH, self.EXPERTS, P))
            if embed_on == "cpu":
                raise Refused("embed_on 'cpu' is one card's: a group's card 0 reads the table in place")
        self.QHC, self.KVHC, self.EC = self.QH // P, self.KVH // P, self.EXPERTS // P   # a card's share
        # ⭐ THE FULL LAYERS' CACHE IN TIERS (`kv`, ⚖ 2026-11-27 *"put the tiered cache for inkling in 1.8.0"*, as Qwen's):
        #   "tiered" keeps every key and value rotated a head at a time, every position in TurboQuant at 8 bits and the
        #   first positions and the latest in halves (`tiers` [first, hot]: the first 256, and a window of the latest
        #   4,096 to 8,192 that moves 4,096 at a time) — a position's keys and values 16.6 KB against fp16's 32.3;
        #   "fp16" every position in halves, as before (▶ the package's contracts/objects/layer.cuh). A sliding layer's ring
        #   of its window stays in halves either way. `MEASURED` node03: two MI50s hold the model's whole length, 1,048,576
        #   positions (fp16: 544,768); against HF as the halves; at 2,000 positions 3% under fp16 on one card, 2% on two;
        #   after 20,035, 10% over it a token on one card and on two
        #   (measurements/2026-11-27_inkling2_tiered_cache_node03.md).
        if kv not in ("tiered", "fp16"):
            raise Refused("kv is 'tiered' or 'fp16', not %r" % (kv,))
        self.TIERED = kv == "tiered"
        first, hot = tiers if tiers is not None else (256, 4096)
        # the hot window holds every position the position bias reaches (the window) and a chunk past them, so the tiers
        #   before it take no bias (▶ the package's layer__abi.cuh `tiers_attend_row`)
        if not (isinstance(first, int) and isinstance(hot, int)) or hot < self.WINDOW + ROWS_MAX or not 0 <= first <= hot:
            raise Refused("tiers is [first, hot]: the first positions kept in halves and the latest, %d or more, not %r"
                          % (self.WINDOW + ROWS_MAX, tiers))
        self.FIRST_N, self.HOT, self.TIER_BITS = first, hot, 8
        # ⭐ THE EMBEDDING ON THE CPU (`embed_on`), as Qwen's and Ministral's: a token's row decoded by the CPU worker from
        #   its own copy of the table and handed to the card, HIDDEN halves. Through an OpenCL 1.2 family the card's reading
        #   its row in place keeps the table twice and crosses it whole each token, both ways — `MEASURED` on the
        #   precision's 5060 Ti 463 MB a way, a token 161–170 ms for the card's 31.9 (measurements/2026-11-24_nn213_
        #   inkling2_rates_precision.md ⑧). `"auto"`: the CPU there alone; this program has the CPU worker either way.
        if embed_on not in ("auto", "card", "cpu"):
            raise Refused("embed_on is 'auto', 'card' or 'cpu', not %r" % (embed_on,))
        self.EMBED_CPU = embed_on == "cpu" or (embed_on == "auto" and machine.silicon in OPENCL1_FAMILIES and P == 1)
        # ⭐ A PROMPT AS ROWS (`prompt_rows`): its positions a chunk of this many at a time, every application over the chunk
        #   at once (▶ inkling2.lisp `rows`); 0 reads it a position at a time, as a conversation's later positions are
        if not 0 <= int(prompt_rows) <= ROWS_MAX:
            raise Refused("prompt_rows is 0 … %d, not %r" % (ROWS_MAX, prompt_rows))
        self.ROWS = int(prompt_rows)
        # ⭐ A CARD'S TIER OF THE ROUTED EXPERTS (`card_experts_gb`, NN-48's, as Qwen's): the card keeps that many GB of the
        #   experts picked most, a slot an expert laid as the CPU's, promoted from the CPU's memory — the experts in RAM,
        #   or the disk's cache there — while the CPU keeps every one; a position's picks the card holds computed there,
        #   the rest by the CPU, the two sums added (▶ inkling2.lisp `experts`). `card_line` fixes the prompt's threshold
        #   of picks past which a chunk promotes an expert (else measured at boot, ▶ `expert_tier.calibrate`);
        #   `card_landing` the promotions a visit lands. ⛳ A routed sum split between the card and the CPU repeats from
        #   boot, not from one request to the next, as the tier fills (NN-70). `MEASURED` node03, the experts in RAM: a
        #   4 GB tier 24.1 tokens/s against 16.8, the prompt 132 positions a second against 44
        #   (measurements/2026-11-26_inkling2_card_tier_node03.md).
        if not isinstance(card_experts_gb, (int, float)) or isinstance(card_experts_gb, bool) or card_experts_gb < 0:
            raise Refused("card_experts_gb is the card's room for a tier of experts, in GB, not %r" % (card_experts_gb,))
        self.CARD_GB, self.CARD_LINE, self.CARD_LANDING = float(card_experts_gb), card_line, int(card_landing)
        if self.CARD_GB and experts_on == "card":
            raise Refused("with the experts on the card there is no tier of them: no card_experts_gb")
        if self.CARD_GB and machine.cpu not in CPU_FAMILIES:
            raise Refused("a card's tier of experts is promoted from a processor's memory: the CPU worker is %s, not a "
                          "processor's family" % (machine.cpu,))
        # ⭐ THE FULL LAYERS' ROWS NO CONVERSATION HAS REACHED, LENT TO THE TIER (NN-93, as Qwen's — ▶ `_lend`):
        #   `lend_cache` false keeps the tier to its own run. `MEASURED` node03, 16 GB of an MI50: the boot's choice at max
        #   833,536 positions with the cache in tiers, the tier lent 12.69 GB
        #   (measurements/2026-11-27_inkling2_tiered_cache_node03.md)
        self.LEND_ON = bool(lend_cache)
        # ⭐ A PROMPT READ LAYER-MAJOR, ITS EXPERTS STREAMED ONTO THE CARD (`stream`, NN-226 — ▶ deepseek4.py's and glm5.py's):
        #   a slice of SLICE_CHUNKS chunks of ROWS, every application once over it — each chunk's verbs before the experts,
        #   the layer's experts once over all the slice's rows on the card, the tier's and the rest through its ring, each
        #   chunk's verb after them (▶ inkling2.lisp `rows_slice`): an expert crosses the link once a slice and an
        #   application, not once a chunk. `true` eight chunks, a number as many as its rows need. Only where the card holds
        #   a tier, on one card, the prompt as rows; else the prompt a chunk at a time, as without it
        if not (stream is False or stream is True or (isinstance(stream, int) and not isinstance(stream, bool) and stream >= 0)):
            raise Refused("stream is true, false or a slice's rows, not %r" % (stream,))
        # ⛳ NOT THROUGH OPENCL: there a streamed slice gains the prompt little or nothing and parts from a position at a
        #   time past the bound — `MEASURED` the precision's 5060 Ti through nvidia_opencl1, 1,500 positions, 512-row
        #   slices: 53.9 positions/s against 71.2, B to A 1.106 after the prompt against A to HF 0.686
        #   (measurements/2026-11-29_inkling_stream_precision.md ⑤); node03's MI50 through khronos_opencl2, the same
        #   command: 58.4 against 68.8, B to HF 1.098 on average against A's 0.780, and after 20,035 positions 16.9
        #   against 15.7 (measurements/2026-11-29_inkling_stream_mi50_node03.md) — so refused, and autotune keeps the
        #   chunks there
        if stream and machine.silicon in OPENCL_FAMILIES:
            raise Refused("stream is refused through OpenCL (%s): its slices gain the prompt little or nothing there and "
                          "part from a position at a time" % machine.silicon)
        # ⭐ OVER A GROUP OF CARDS TOO (⚖ 2026-11-30 *"the setup is the same as the single card one as they were already
        #   split per card"*): a group holds its experts on its cards, each its share, so a slice reads them where they
        #   are — no tier, no ring — and every card holds the slice and runs every application once over it
        #   (▶ inkling2_tp.lisp `rows_slice`)
        self.STREAM = bool(stream) and bool(self.ROWS) and (self.CARD_GB > 0 or P > 1)
        self.SLICE_CHUNKS = (8 if stream is True else max(1, -(-int(stream) // self.ROWS))) if self.STREAM else 1
        self.SLICE_ROWS = self.ROWS * self.SLICE_CHUNKS if self.STREAM else 0
        if self.SLICE_ROWS > SLICE_ROWS_MAX:
            raise Refused("a streamed slice is at most %d rows (the package's SLICE_ROWS_MAX), not %d"
                          % (SLICE_ROWS_MAX, self.SLICE_ROWS))
        self._plan()
        if experts_on == "card":
            experts_from = "ram"                   # none of them the CPU's: nothing read from a file
        self.EXPERTS_FROM = experts_file.choose(experts_from, self.EXPERTS * self.LAYERS * self.EPLAN.slot_bytes)
        if self.CARD_GB and self.EXPERTS_FROM not in ("ram", "disk"):
            raise Refused("a card's tier of experts comes from the experts in RAM or their cache there — experts_from 'ram' "
                          "or 'disk', not %r" % (self.EXPERTS_FROM,))
        self.experts_dir = experts_dir or os.path.join(folder.path, "experts")
        self.SLOTS = None
        if self.EXPERTS_FROM == "disk":
            self.SLOTS = min(self.EXPERTS * self.LAYERS,
                             experts_file.cache_bytes(self.EXPERTS * self.LAYERS * self.EPLAN.slot_bytes, experts_ram_gb)
                             // self.EPLAN.slot_bytes)
            if self.SLOTS < 4 * self.TOPK:
                raise NoRoom("%d experts is too few for a cache of them" % self.SLOTS)
        self.cpu_arena = (self.SLOTS if self.SLOTS is not None else self.EXPERTS * self.LAYERS) * self.EPLAN.slot_bytes
        # the CPU worker's device: the whole machine (▶ `experts_file.cpu_device`)
        self.CPU_DEVICE = experts_file.cpu_device(machine, self.cpu_arena if experts_on == "cpu" else 0)
        # ⭐ THE CPU'S EXPERTS A SOCKET EACH (`experts_sockets` 2, NN-250 — ▶ `experts_file.sockets`): worker CPU + s on
        #   socket s's cores and memory holds its share of every layer's experts (▶ `experts_file.shares`), its table's FIRST
        #   and COUNT as a group's card holds its range; each is given a position's handed input and a chunk's handed inputs, sums the
        #   picks in its share, and the card adds the two sums (▶ inkling2.lisp `experts`, inkling2_cpu.lisp). The experts
        #   from RAM, on one card, the embedding the card's.
        self.SOCKETS = experts_file.sockets(experts_sockets, machine, self.cpu_arena,
                                            experts_on == "cpu" and self.EXPERTS_FROM == "ram" and P == 1 and not self.EMBED_CPU,
                                            "the CPU's experts from RAM (experts_from 'ram'), on one card, the embedding there")
        self.SHARES = experts_file.shares(self.EXPERTS, self.SOCKETS)
        if self.SOCKETS > 1:                       # the card's copy of the second socket's sums, a position's and a chunk's
            self.BUFS.update(routed_socket=self.H * 2, routed_rows_socket=max(self.ROWS, 1) * self.H * 2)
        # ⭐ A's PRODUCTS APART (src/docs/design/pending/integer_experts.md §2): where A's routed experts are summed over two
        #   workers — a card's tier beside the CPU — each keeps its picks' products apart, a slot a pick (the tables' cell 4),
        #   and the card sums them all in ascending expert index (▶ inkling2.lisp `experts`): a position's sum, and a
        #   chunk's, the one-worker sum's bits whichever worker computed each pick. ⛳ Not yet a socket each: the card holds
        #   no experts table there to sum by, so two sockets' sums are added as halves, as before.
        self.EXPERTS_APART = (self.CARDS == 1 and self.EXPERTS_ON == "cpu" and self.SOCKETS == 1 and self.CARD_TIER
                              and self.CPU_CELL == 3 and self.CARD_CELL == 3)
        if self.EXPERTS_APART:
            self.CPU_CELL = self.CARD_CELL = 4
        if self.EXPERTS_APART:                     # the card's products and its copy of the CPU's, a slot a pick
            slots, rows_slots = 4 * self.TOPK * self.H, max(self.ROWS, 1) * 4 * self.TOPK * self.H
            self.BUFS.update(routed_tier=slots, routed_rows_tier=rows_slots, routed_others=slots, routed_rows_others=rows_slots)

    # ── what goes where ─────────────────────────────────────────────────────────────────────────────────────────────
    def loops(self, l):
        return self.LOOP_FROM <= l < self.LOOP_TO

    def names_of(self, l):
        """The records of layer `l` the card holds as planes: its matrices and the vectors the program reads in place."""
        n = list(PROJECTIONS) + list(VECTORS) + (list(FULL) if l in self.FULL else list(SLIDING))
        return n + (list(CONTROLLERS) if self.loops(l) else [])

    def _loaded_of(self, l):
        """What layer `l` loads, a slot each: its records, the members of a join in their joined slot (▶ `JOINED`)."""
        names, joins = set(self.names_of(l)), []
        for j, members in JOINED.items():
            if all(m in names for m in members):
                ds = {self.b.record(l, m).d for m in members}
                if len(ds) == 1 and ds != {16}:
                    joins.append(j)
        joined = {m for j in joins for m in JOINED[j]}
        return [n for n in self.names_of(l) if n not in joined] + joins

    def _cut(self, n):
        """How a card of a tensor-parallel group cuts record `n`: ("rows" or "cols", the rows or columns a head, its heads)
        — its query heads' or its key and value heads' — or None where every card holds it whole."""
        if self.CARDS == 1:
            return None
        if n in ("self_attn.q_proj.weight", "self_attn.gate_attn.weight"):
            return "rows", self.AD, self.QHC
        if n == "self_attn.wr_du.weight":
            return "rows", self.DREL, self.QHC
        if n in ("self_attn.attn_sink_proj.weight", "self_attn.q_l2_clip.scale", "self_attn.rel_l2_clip.scale"):
            return "rows", 1, self.QHC                          # a row a query head
        if n in ("self_attn.k_proj.weight", "self_attn.v_proj.weight"):
            return "rows", self.AD, self.KVHC
        if n in ("self_attn.k_sconv.weight_proj", "self_attn.v_sconv.weight_proj"):
            return "rows", self.CONV_K, self.KVHC               # a key or value head's four made taps
        if n == "self_attn.o_proj.weight":
            return "cols", self.AD, self.QHC
        return None

    def _part(self, l, n, card):
        """Card `card`'s bytes of layer `l`'s record `n` (codes, scales), or None where it holds it whole (▶ `_cut`)."""
        cut = self._cut(n)
        if cut is None:
            return None
        how, each, heads = cut
        span = each * heads
        if how == "rows":
            return NL.dense_part(self.b, n, l, rows=[(card * span, span)])
        return NL.dense_part(self.b, n, l, cols=(card * span, (card + 1) * span))

    def _joined_plan(self, j, l):
        """A joined slot's plan — its members' codes one after another, then their scales — and where each member lies
        in it (`MEMBER`: the join, its codes' offset and bytes, its scales' offset and bytes): a card's part of each, in
        a group."""
        at_d = at_l = 0
        for m in JOINED[j]:
            r, part = self.b.record(l, m), self._part(l, m, 0)
            d_n, l_n = (r.data_span()[1], r.lut_span()[1]) if part is None else (len(part[0]), len(part[1]))
            self.MEMBER[m] = (j, at_d, d_n, at_l, l_n)
            at_d, at_l = at_d + d_n, at_l + l_n
        return NL.SlotPlan(at_d, 0, 0, at_l)

    def _decode(self, l, n):
        """A layer's record as the values it stands for (the pack's reader's: exact ones are the halves themselves)."""
        r = self.b.record(l, n)
        return NU.decode_record(r.rec, self.b.blob(l)).astype(np.float64)

    def _global(self, name):
        """A global record kept exact, as its halves' values."""
        g = self.global_[name]
        if int(g["d"]) != 16:
            raise Refused("%s is packed at d=%d: this program reads it exact" % (name, g["d"]))
        return np.frombuffer(np.asarray(g["vbr_data"]).tobytes(), dtype="<f2").astype(np.float64).reshape(g["original_shape"])

    def _plan(self):
        b, H = self.b, self.H
        for n in sorted({n for l in self.run_layers for n in self.names_of(l)}):   # a matrix's width one for every layer:
            ds = {b.record(l, n).d for l in self.run_layers if n in self.names_of(l)}  # the program reads one `mv`
            if len(ds) != 1:
                raise Refused("%s is packed at widths %s across the layers" % (n, sorted(ds)))
        self.LOADED = {l: self._loaded_of(l) for l in self.run_layers}
        self.ALL = sorted({n for l in self.run_layers for n in self.LOADED[l]})
        self.TYPE = {n: i for i, n in enumerate(self.ALL)}
        first = {n: next(l for l in self.run_layers if n in self.LOADED[l]) for n in self.ALL}
        self.MEMBER = {}
        part = lambda n: self._part(first[n], n, 0)            # noqa: E731 — a group's card's part, its slot's size
        self.PLAN = {n: self._joined_plan(n, first[n]) if n in JOINED else NL.dense_plan(b, n, first[n]) if part(n) is None
                     else NL.SlotPlan(len(part(n)[0]), 0, 0, len(part(n)[1])) for n in self.ALL}
        self.COUNT = {n: sum(1 for l in self.run_layers if n in self.LOADED[l]) for n in self.ALL}
        self.EPLAN = NL.expert_plan(b, 0, self.EXPERTS)
        head = self.global_["lm_head.weight"]
        data, lut = np.asarray(head["vbr_data"]).tobytes(), np.asarray(head["vbr_lut"]).astype("<f2").tobytes()
        head.pop("vbr_data", None), head.pop("vbr_lut", None)   # one copy held, not two (▶ qwen4_exp.py's `_plan`)
        self.GLOBAL = {"head": (data, lut, NL.SlotPlan(len(data), 0, 0, len(lut)))}
        self.T_GLOBAL = {k: len(self.ALL) + i for i, k in enumerate(self.GLOBAL)}
        self.T_EXPERTS = len(self.ALL) + len(self.GLOBAL)          # the card's own experts, where it holds them
        self.T_CEXP = self.T_EXPERTS                               # …or its tier's slots, where it keeps one
        if self.CARDS > 1:            # a group: the head card 0's alone, its collection last, every other card's types before it
            self.T_EXPERTS = self.T_CEXP = len(self.ALL)
            self.T_GLOBAL = {"head": len(self.ALL) + 1}
        self.CARD_TIER = self.CARD_GB > 0
        self.CARD_SLOTS = (max(self.LAYERS, int(self.CARD_GB * (1 << 30)) // self.EPLAN.slot_bytes)
                           if self.CARD_TIER else 0)            # a slot a layer at the least
        self.HEAD_BITS = int(head["d"])
        emb = self.global_["model.language_model.embed_tokens.weight"]
        self.emb_data = np.asarray(emb["vbr_data"]).tobytes()
        self.emb_lut = np.asarray(emb["vbr_lut"]).astype("<f2").tobytes()
        emb.pop("vbr_data", None), emb.pop("vbr_lut", None)
        self.EMB_ROW_BYTES, self.EMB_BITS, self.EMB_DATA_BYTES = int(emb["row_bytes"]), int(emb["d"]), len(self.emb_data)
        self.TABLE_BYTES = (len(self.emb_data) + len(self.emb_lut) + 255) // 256 * 256
        self.arena = (sum(self.PLAN[n].slot_bytes * self.COUNT[n] for n in self.ALL)
                      + sum(p.slot_bytes for _, _, p in self.GLOBAL.values())
                      + (self.EC * self.LAYERS * self.EPLAN.slot_bytes if self.EXPERTS_ON == "card" else 0)
                      + self.CARD_SLOTS * self.EPLAN.slot_bytes)
        # a card's heads — every head on one card, its share in a group — and their widths
        QH, KVH, I, ctx = self.QHC, self.KVHC, self.INTER, self.max_context
        QW, KVW, RW = QH * self.AD, KVH * self.AD, QH * self.DREL
        # the card's working buffers, their bytes (▶ `_buffers`)
        # the verbs' scratch, as layer__abi.cuh lays it out: every part a site keeps to itself
        scratch = (3 * H + 6 * H + 4 * H + 2 * self.RANK + 2 * H + 3 * QW + 4 * KVW + KVH * self.CONV_K
                   + 4 * RW + QH + 5 * QW + 2 * H + self.EXPERTS + H)
        # a chunk of a prompt as rows: a row a position of the stream, its states, what a pass leaves, the messages, the
        #   handed input (its picks in it), the residual, the attention's answer, the experts' sums; the scratch a position's
        #   parts and then the chunk's (▶ layer__abi.cuh `chunk`); nn's rows routine's scratch over the chunk's picks
        R = max(self.ROWS, 1)
        self.HANDED_INPUT_ROW = ((2 * (H + 16) + 7) & ~7) + 8 * self.TOPK
        per_row = (4 + 25 * H + 7 * QW + 4 * RW + QH + 4 * KVW + 2 * KVH * self.CONV_K + 2 * self.RANK
                   + self.EXPERTS)             # ▶ layer__abi.cuh `chunk`: its parts, a row a position
        picks = R * self.TOPK
        self.ROUTED_ROWS_SCRATCH = max(1 << 20, 2 * R * H + 18 * picks + 8 * picks * I + 4 * picks * H + 64)
        self.BUFS = dict(
            signs=1024, ones512=1024, signs_row=H * 2, ones=H * 2, zeros=H * 2, res=64, stream=H * 2, loop_start=H * 2,
            states=STATES_ROWS * H * 2, pass_states=2 * H * 2, messages=4 * H * 2, mix_scores=4 * 8 * 4, inputs=3 * H * 2,
            attention_answer=H * 2, attention_convolved=H * 2, residual=H * 2, experts_mix=H * 2, handed_input=2 * (H + 16),
            routed=H * 2, bias=QH * ctx * 4, scores=QH * ctx * 4,
            POSITION_SCALE=max(64, ctx * 2 if ctx > self.TAU_FLOOR else 64), work_scratch=scratch * 2,
            # the card's experts' scratch: a chunk's where it computes any; with a tier also an expert's copy, what the
            #   boot times a promotion by (▶ `_tier`)
            experts_scratch=(max(self.ROUTED_ROWS_SCRATCH, self.EPLAN.slot_bytes) if self.CARD_TIER else
                             self.ROUTED_ROWS_SCRATCH if self.EXPERTS_ON == "card" else 1 << 20),
            embedding_rotated=H * 2, embedding_unsigned=H * 2, embedding=H * 2, final_mix=H * 2,
            final_normed=H * 2, final_normed_rotated=H * 2, logits_h=self.VOCAB * 2)
        self.BUFS.update(
            stream_rows=R * H * 2, loop_start_rows=R * H * 2, states_rows=R * STATES_ROWS * H * 2,
            pass_states_rows=R * 2 * H * 2, messages_rows=R * 4 * H * 2, handed_inputs=R * self.HANDED_INPUT_ROW,
            residual_rows=R * H * 2, answer_rows=R * H * 2, routed_rows=R * H * 2,
            rows_scratch=(scratch + 4 + R * per_row + 2 * (self.WINDOW + R) * KVW) * 2,
            # the chunk's attention scores, a row's heads over its window: as many rows as 64 MB holds, one at the least
            scores_rows=max(QH * ctx * 4, min(R * QH * max(self.WINDOW, ctx) * 4, 64 << 20)))
        if self.CARD_TIER:                         # the card's share of a position's sum, and of a chunk's
            self.BUFS.update(routed_tier=H * 2, routed_rows_tier=R * H * 2)
        # what the program reads that the load makes: the convolutions' taps, the bias's table a row a distance, the
        # learned queries, the two global norms (▶ `_made`) — a name and its bytes, written once
        self.MADE = {}
        # a conversation's state: an application's keys and values — a full layer's a row a position, a sliding one's
        #   the ring of its window — and the three inputs before the next position of its four convolutions
        self.STATE = {}
        rb = -(-self.AD // (16 // self.TIER_BITS)) * 2          # nn's TurboQuant row: a key or value head
        self.TIER_ROW = KVH * rb                                # a position's codes, an application's keys or values
        for a in range(self.APPLICATIONS):
            full = self.layer_of(a) in self.FULL
            rows = ctx if full else min(ctx, self.WINDOW)
            if full and self.TIERED:                            # its tiers (▶ the package's contracts/objects/layer.cuh)
                for kind in ("key", "value"):
                    self.STATE["%s_codes_%d" % (kind, a)] = ctx * self.TIER_ROW
                    self.STATE["%s_scales_%d" % (kind, a)] = ctx * KVH * 2
                    self.STATE["fast_%ss_%d" % (kind, a)] = (self.FIRST_N + 2 * self.HOT) * KVW * 2   # the first, the hot window
            else:
                self.STATE["keys_%d" % a] = self.STATE["values_%d" % a] = rows * KVW * 2
            self.STATE["key_history_%d" % a] = self.STATE["value_history_%d" % a] = 3 * KVW * 2
            self.STATE["attention_history_%d" % a] = self.STATE["experts_history_%d" % a] = 3 * H * 2
        # ⭐ WITH A TIER, THE FULL LAYERS' KEYS AND VALUES IN THE EXPERTS' ARENA (NN-93): a collection of their own, a slot
        #   an application — keys in its up half, values in its down — so the rows past a conversation's length, which
        #   nothing reads (▶ the package's layer__abi.cuh: a full layer reads `pos + 1` rows), are memory the tier may be
        #   lent: `most` slots a region at the most, two regions an application
        self.T_KV, self.KVPLAN, self.KV_APPS, self.LEND = None, None, [], None
        self.TIER_LEAST = self.LAYERS * self.EPLAN.slot_bytes           # the least tier it takes: a slot a layer
        full = [a for a in range(self.APPLICATIONS) if self.layer_of(a) in self.FULL]
        if self.CARD_TIER and self.LEND_ON and full:
            # in tiers the lent rows are the codes', a row a position's (the scales, the first and the hot window apart)
            row = self.TIER_ROW if self.TIERED else KVW * 2
            kv = ctx * row
            self.T_KV, self.KVPLAN, self.KV_APPS = self.T_EXPERTS + 1, NL.SlotPlan(kv, 0, 0, kv), full
            for a in full:
                for name in (("key_codes_%d", "value_codes_%d") if self.TIERED else ("keys_%d", "values_%d")):
                    del self.STATE[name % a]
            self.arena += len(full) * self.KVPLAN.slot_bytes
            most = kv // self.EPLAN.slot_bytes
            if most:
                self.LEND = dict(row=row, regions=2 * len(full), most=most)
        # a position's place in a ring, taken from the position by subtraction: the window times each power of two
        #   below the context, the largest first (▶ inkling2.lisp `ring`)
        self.RING_POW = []
        w = self.WINDOW
        while w < ctx:
            self.RING_POW.insert(0, w)
            w *= 2
        # ⭐ THE RING AND THE SLICE (`stream`, ▶ deepseek4.py's): the ring two of the largest batch of whole experts, a
        #   collection of its own, so streaming a layer gives up none of the tier's; the slice one slot of its rows — their
        #   streams, the loop's start, their states, what a pass leaves, the messages, the handed inputs, the residuals, the
        #   attention's answers, the experts' sums — and nn's rows routine's scratch over all the slice's picks
        self.T_STREAM = self.T_SLICE = self.SLICE = self.SLICE_PLAN = None
        if self.STREAM:
            if self.CARDS == 1:                    # one card streams its experts through the tier's ring
                self.T_STREAM = (self.T_KV if self.T_KV is not None else self.T_EXPERTS) + 1
                self.T_SLICE = self.T_STREAM + 1
            else:                                  # a group's experts are its cards': the slice alone, card 0's head after it
                self.T_SLICE = self.T_EXPERTS + 1
                self.T_GLOBAL = {"head": self.T_SLICE + 1}
            S = self.SLICE_ROWS
            sp = S * self.TOPK
            parts = [("stream", S * H * 2), ("loop_start", S * H * 2), ("states", S * STATES_ROWS * H * 2),
                     ("pass_states", S * 2 * H * 2), ("messages", S * 4 * H * 2), ("handed_inputs", S * self.HANDED_INPUT_ROW),
                     ("residual", S * H * 2), ("answer", S * H * 2), ("routed", S * H * 2),
                     ("scratch", max(1 << 20, 2 * S * H + 18 * sp + 8 * sp * I + 4 * sp * H + 64))]
            self.SLICE, at = {}, 0
            for name, size in parts:
                self.SLICE[name] = (at, size)
                at = (at + size + 4095) // 4096 * 4096
            self.SLICE_PLAN = NL.SlotPlan(at, 0, 0, 256)
            self.arena += ((2 * expert_tier.STREAM_BATCH_MAX * self.EPLAN.slot_bytes if self.T_STREAM is not None else 0)
                           + self.SLICE_PLAN.slot_bytes)

    def layer_of(self, a):
        """The layer application `a` is of: the layers before the loop, the loop's a pass after another, the rest."""
        span = self.LOOP_TO - self.LOOP_FROM
        if a < self.LOOP_FROM:
            return a
        if a < self.LOOP_FROM + self.PASSES * span:
            return self.LOOP_FROM + (a - self.LOOP_FROM) % span
        return a - (self.PASSES - 1) * span

    def _bias_table(self, l):
        """Layer `l`'s position bias, [16, extent], laid a row a distance for the program's `score` — the last row it
        reads is distance 0, as a cache's last row is the position itself. A sliding layer's: the table, the furthest
        distance first, twice over — a ring standing at `slot` reads it from `window − 1 − slot`. A full layer's: as
        many rows as the context, the furthest first, zeros where the distance is past the extent."""
        far_first = np.ascontiguousarray(self._decode(l, "self_attn.rel_logits_proj.proj").T[::-1])
        if l not in self.FULL:
            return np.concatenate([far_first, far_first])
        rows = np.zeros((self.max_context, self.DREL))
        n = min(self.max_context, self.EXTENT)
        rows[-n:] = far_first[-n:]
        return rows

    def _made(self, card=0):
        """The buffers the load writes from the pack's exact records, by name — card `card`'s key and value heads' taps."""
        H, made, KVWC = self.H, {}, self.KVHC * self.AD
        for l in self.run_layers:
            full = l in self.FULL
            for key, rec in CONVOLUTIONS:               # a row a lag, this position's first
                if full and key in ("key", "value"):       # [4, channels]
                    taps = self._decode(l, rec + "static_w")
                else:                              # [channels, 1, 4]: the last tap this position's — lag 0
                    taps = self._decode(l, rec + "weight")[:, 0, ::-1].T
                taps = taps[:self.CONV_K]
                if key in ("key", "value"):        # a card's heads' channels: all of them on one card
                    taps = taps[:, card * KVWC:(card + 1) * KVWC]
                made["%s_taps_%d" % (key, l)] = _half(np.ascontiguousarray(taps))
            made["bias_table_%d" % l] = _half(self._bias_table(l))
            if l:
                made["attention_query_%d" % l] = _half(self._decode(l, "attn_query"))
            made["experts_query_%d" % l] = _half(self._decode(l, "mlp_query"))
        qm = self._global("model.language_model.cross_pass_queries")
        qkv = self._global("model.language_model.cross_pass_kv_queries")
        for i, l in enumerate(range(self.LOOP_FROM, self.LOOP_TO)):   # to the query, the key, the value, the experts
            made["message_queries_%d" % l] = _half(np.stack([qm[2 * i], qkv[2 * i], qkv[2 * i + 1], qm[2 * i + 1]]))
        made["embedding_norm"] = _half(self._global("model.language_model.embed_norm.weight"))
        made["final_norm"] = _half(self._global("model.language_model.norm.weight"))
        made["final_query"] = _half(self._global("model.language_model.output_query"))
        return made

    def _made_sizes(self):
        """`_made`'s names and bytes without decoding a record: what the pools are sized by before the boot."""
        H, KVW, sizes = self.H, self.KVHC * self.AD, {}
        for l in self.run_layers:
            for key, n in (("key", KVW), ("value", KVW), ("attention", H), ("experts", H)):
                sizes["%s_taps_%d" % (key, l)] = self.CONV_K * n * 2
            sizes["bias_table_%d" % l] = (self.max_context if l in self.FULL else 2 * self.EXTENT) * self.DREL * 2
            if l:
                sizes["attention_query_%d" % l] = (3 if l in self.FULL else 1) * H * 2
            sizes["experts_query_%d" % l] = H * 2
        for l in range(self.LOOP_FROM, self.LOOP_TO):
            sizes["message_queries_%d" % l] = 4 * H * 2
        sizes.update(embedding_norm=H * 2, final_norm=H * 2, final_query=H * 2)
        return sizes

    def device_params(self):
        """The boot's sections: the card's (its pools, its arena, its collections) and the CPU worker's (the experts)."""
        types = "".join("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:%d\n"
                        % (self.TYPE[n], self.PLAN[n].up_bytes, self.TYPE[n], self.PLAN[n].down_bytes, self.TYPE[n],
                           self.COUNT[n]) for n in self.ALL)
        head = ""                                  # the head's collection, card 0's alone in a group
        for k, t in self.T_GLOBAL.items():
            p = self.GLOBAL[k][2]
            head += ("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:1\n"
                     % (t, p.up_bytes, t, p.down_bytes, t))
        n_types = len(self.ALL)
        if self.EXPERTS_ON == "card" or self.CARD_TIER:          # every expert — a card's range in a group — or the tier's
            e = self.EPLAN
            types += ("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:%d\n"
                      % (self.T_EXPERTS, e.up_bytes, self.T_EXPERTS, e.down_bytes, self.T_EXPERTS,
                         self.CARD_SLOTS if self.CARD_TIER else self.EC * self.LAYERS))
            n_types += 1
            if self.LEND:                          # the links for the slots the tier may be lent (▶ nn's `__lendable`)
                types += "nn__expert__type%d__lendable:%d\n" % (self.T_CEXP, self.LEND["regions"] * self.LEND["most"])
        if self.T_KV is not None:                  # the full layers' keys and values, a slot an application
            p = self.KVPLAN
            types += ("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:%d\n"
                      % (self.T_KV, p.up_bytes, self.T_KV, p.down_bytes, self.T_KV, len(self.KV_APPS)))
            n_types += 1
        for t, p, n in ((self.T_STREAM, self.EPLAN, 2 * expert_tier.STREAM_BATCH_MAX), (self.T_SLICE, self.SLICE_PLAN, 1)):
            if t is not None:                      # the ring a prompt streams through, and the slice's one slot
                types += ("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:%d\n"
                          % (t, p.up_bytes, t, p.down_bytes, t, n))
                n_types += 1
        common = ("nn__cartridge_sink__tokens:1\nnn__cartridge_sink__bytes_per_token_layer:64\n"
                  "nn__cartridge_tq4__tokens:1\nnn__cartridge_tq4__bytes_per_token_layer:64\n"
                  "nn__cartridge_tq6__tokens:1\nnn__cartridge_tq6__bytes_per_token_layer:64\n"
                  "nn__cartridge_fp32__tokens:1\nnn__cartridge_fp32__bytes_per_token_layer:64\n"
                  "nn__model__kv_cache_layers_fullattn:%d\nnn__model__kv_cache_layers_deltanet:0\n"
                  "nn__conversation__text_size_kb:4\nnn__deltanet_state__bytes_per_layer:64\n"
                  "nn__model__layer_types:%s\n" % (self.LAYERS, "f" * self.LAYERS))
        H = self.H
        self.MADE_BYTES = self._made_sizes()
        card_asks = list(self.BUFS.values()) + list(self.MADE_BYTES.values()) + list(self.STATE.values())
        reach = max(self.BUFS.values())
        # the card's and the CPU's classes the same sizes, name for name: a copy between the two reads the source
        #   buffer's room from its class in the copying worker's own table (▶ qwen4_exp.py `device_params`)
        self.CLASSES = _Sizes._classes(card_asks, 2, reach)
        head_arena = sum(p.slot_bytes for _, _, p in self.GLOBAL.values())

        def card(k):
            """Card `k`'s section: card 0 the head and the embedding's table too."""
            arena = self.arena - (head_arena if k else 0)
            return (_Sizes._pools(self.CLASSES, card_asks, 2, reach)
                    + "nn__expert_cache_l1__size_mb:%d\n" % ((arena + (256 << 20)) >> 20) + common
                    + "nn__expert__types:%d\n%s" % (n_types + (0 if k else len(self.T_GLOBAL)), types + ("" if k else head))
                    + "nn__ram_buffer_result__size_bytes:64\nnn__ram_buffer_result__qty:1\n"
                      "nn__ram_buffer_experts__size_bytes:64\nnn__ram_buffer_experts__qty:1\n"
                      "nn__ram_buffer_table__size_bytes:%d\nnn__ram_buffer_table__qty:1\n"
                    % (256 if self.EMBED_CPU or k else self.TABLE_BYTES))
        p = self.EPLAN
        slots = self.SLOTS if self.SLOTS is not None else self.EXPERTS * self.LAYERS
        if self.EXPERTS_ON == "card":
            slots = 1                              # the CPU worker holds none
        self.cpu_arena = slots * p.slot_bytes
        self.CPU_BUFS = dict(cpu_signs=1024, cpu_zeros=H * 2, cpu_handed_input=2 * (H + 16), cpu_routed=H * 2,
                             cpu_scratch=self.ROUTED_ROWS_SCRATCH,
                             # a chunk's handed inputs and the experts' sums over it (▶ inkling2_cpu.lisp)
                             cpu_handed_inputs=max(self.ROWS, 1) * self.HANDED_INPUT_ROW, cpu_routed_rows=max(self.ROWS, 1) * H * 2)
        if self.EXPERTS_APART:                     # the CPU's picks' products, a slot a pick (▶ EXPERTS_APART)
            self.CPU_BUFS.update(cpu_routed=4 * self.TOPK * H, cpu_routed_rows=max(self.ROWS, 1) * 4 * self.TOPK * H)
        if self.EMBED_CPU:
            self.CPU_BUFS["c_emb"] = H * 2         # a token's row, decoded from the CPU's table (▶ inkling2_cpu.lisp)
        cpu_asks = list(self.CPU_BUFS.values())
        cpu_classes = self.CLASSES[:-1] + [max(self.CLASSES[-1], _Sizes._room(max(cpu_asks)))]

        def cpu(slots):
            """A CPU worker's section, holding `slots` experts — every one, or with `experts_sockets` its socket's share."""
            return (_Sizes._pools(cpu_classes, cpu_asks, 1, max(cpu_asks))   # ▶ qwen4_exp.py's CPU_SPARES (the Precision, 12-02)
                    + "nn__expert_cache_l1__size_mb:%d\n" % ((slots * p.slot_bytes + (256 << 20)) >> 20) + common
                    + "nn__expert__types:1\nnn__expert__type0__up_bytes:%d\nnn__expert__type0__down_bytes:%d\n"
                      "nn__expert__type0__slots:%d\n" % (p.up_bytes, p.down_bytes, slots))
        sections = {k: card(k) for k in range(self.CARDS)}
        sections[self.CPU] = cpu(slots if self.SOCKETS == 1 else self.SHARES[0][1] * self.LAYERS)
        if self.EMBED_CPU:                         # the table's room in the CPU worker's RAM, not the card's
            sections[self.CPU] += ("nn__ram_buffer_result__size_bytes:64\nnn__ram_buffer_result__qty:1\n"
                                   "nn__ram_buffer_experts__size_bytes:64\nnn__ram_buffer_experts__qty:1\n"
                                   "nn__ram_buffer_table__size_bytes:%d\nnn__ram_buffer_table__qty:1\n" % self.TABLE_BYTES)
        for s in range(1, self.SOCKETS):
            sections[self.CPU + s] = cpu(self.SHARES[s][1] * self.LAYERS)
        return sections

    def workers(self):
        """The card — a group's cards, worker `k` device `k` — then the CPU: the whole machine's pool, or with
        `experts_sockets` 2 a worker a socket, device 1 + s."""
        cpus = [(self.m.cpu, self.CPU_DEVICE)] if self.SOCKETS == 1 else [(self.m.cpu, 1 + s) for s in range(self.SOCKETS)]
        return [(self.m.silicon, k) for k in range(self.CARDS)] + cpus

    # ── the load ────────────────────────────────────────────────────────────────────────────────────────────────────
    def load(self, progress=None):
        if self.CARDS > 1:
            return self._load_cards(progress)
        m, b = self.m, self.b
        m.act_as(CARD)
        loader = m.loader()
        for i, l in enumerate(self.run_layers):
            for n in self.LOADED[l]:
                loader.layer_width(l, self.TYPE[n], 1)
                if n not in JOINED:
                    loader.load_dense(b, self.PLAN[n], self.TYPE[n], n, l)
                    continue
                parts = [NL.dense_part(b, member, l) for member in JOINED[n]]
                for member, (data, lut) in zip(JOINED[n], parts):
                    if (len(data), len(lut)) != (self.MEMBER[member][2], self.MEMBER[member][4]):
                        raise Refused("layer %d's %s is not the size of the first layer's" % (l, member))
                loader.load_bytes(self.PLAN[n], self.TYPE[n], l, b"".join(d for d, _ in parts), b"".join(u for _, u in parts))
            if self.CARD_TIER:                     # the tier's band of the layer, empty at boot
                loader.layer_width(l, self.T_CEXP, self.EXPERTS)
            if self.T_STREAM is not None:          # ...and the ring's, which every layer streams through
                loader.layer_width(l, self.T_STREAM, self.EXPERTS)
            if progress:
                progress(i + 1, len(self.run_layers))
        self.KV_AT = {}
        if self.T_KV is not None:                  # the full layers' keys and values, a slot an application
            loader.layer_width(0, self.T_KV, len(self.KV_APPS))
            for i, a in enumerate(self.KV_APPS):
                at = loader.reserve(self.T_KV)
                loader.assign(0, self.T_KV, i, at)
                self.KV_AT[a] = at
        if self.T_SLICE is not None:               # the slice a prompt is read layer-major in, its one slot
            loader.layer_width(0, self.T_SLICE, 1)
            loader.assign(0, self.T_SLICE, 0, loader.reserve(self.T_SLICE))
        for k, t in self.T_GLOBAL.items():
            data, lut, p = self.GLOBAL[k]
            loader.layer_width(0, t, 1)
            loader.load_bytes(p, t, 0, data, lut)
        self.GLOBAL = {k: v[2] for k, v in self.GLOBAL.items()}       # their bytes the engine's now
        if loader.handed() != 0:
            raise Refused("%d slots were reserved and never published" % loader.handed())
        if self.EMBED_CPU:                         # the CPU worker's own (▶ `__init__`)
            m.act_as(self.CPU)
        table = "c_embedding" if self.EMBED_CPU else "EMBEDDING"
        self.EMB_AT = m.buffer(self.TABLE_BYTES, table + "_planes", ram=True)
        m.write(self.EMB_AT, self.emb_data)
        m.write(self.EMB_AT + self.EMB_DATA_BYTES, self.emb_lut)
        # the table as the matrix a program reads a row of: its codes, then one scale a row
        m.matrix_turboquant(table, table + "_planes", self.EMB_DATA_BYTES // 2, self.EMB_DATA_BYTES // 2, self.VOCAB, self.H, self.EMB_BITS)
        m.act_as(CARD)
        self.emb_data = self.emb_lut = None
        self._buffers()
        self._tables()
        if self.EXPERTS_ON == "card":
            self._card_experts(progress)
        self._cpu_experts(progress)
        if self.CARD_TIER:
            self._tier()
            self._lend()
        self._bindings()
        m.define_programs(self._procedures)
        self.b.release()

    def _load_cards(self, progress=None):
        """Tensor parallel: each card its part of every layer (▶ `_cut`), its range of the experts, its buffers and its
        tables, as that card's worker — card 0 the head and the embedding as well. The cards join their group first,
        refused when two of them cannot reach each other's memory (⚖ "tensor parallelism requires DMA"), and again once
        loaded; the program is bound and read once, as card 0."""
        m, b, P, layers = self.m, self.b, self.CARDS, self.run_layers
        m.join_group(self.GROUP, P)
        self.KV_AT, self.AT_OF = {}, {}
        for k in range(P):
            m.act_as(k)
            loader = m.loader()
            for i, l in enumerate(layers):
                for n in self.LOADED[l]:
                    loader.layer_width(l, self.TYPE[n], 1)
                    members = JOINED.get(n, (n,))
                    parts = [self._part(l, member, k) or NL.dense_part(b, member, l) for member in members]
                    if n in JOINED:
                        for member, (data, lut) in zip(members, parts):
                            if (len(data), len(lut)) != (self.MEMBER[member][2], self.MEMBER[member][4]):
                                raise Refused("layer %d's %s is not the size of the first layer's" % (l, member))
                    loader.load_bytes(self.PLAN[n], self.TYPE[n], l, b"".join(d for d, _ in parts),
                                      b"".join(u for _, u in parts))
                if progress:
                    progress(k * len(layers) + i + 1, P * len(layers))
            if k == 0:
                for key, t in self.T_GLOBAL.items():
                    data, lut, p = self.GLOBAL[key]
                    loader.layer_width(0, t, 1)
                    loader.load_bytes(p, t, 0, data, lut)
            if self.T_SLICE is not None:           # the slice a prompt is read layer-major in, its one slot on every card
                loader.layer_width(0, self.T_SLICE, 1)
                loader.assign(0, self.T_SLICE, 0, loader.reserve(self.T_SLICE))
            if loader.handed() != 0:
                raise Refused("card %d: %d slots were reserved and never published" % (k, loader.handed()))
            self._buffers(k)                       # the buffers first: the tables name them
            self._tables(k)
            self._card_experts(progress, k)
        m.join_group(self.GROUP, P)
        m.act_as(CARD)
        self.GLOBAL = {key: v[2] for key, v in self.GLOBAL.items()}   # their bytes the engine's now
        table = "EMBEDDING"
        self.EMB_AT = m.buffer(self.TABLE_BYTES, table + "_planes", ram=True)
        m.write(self.EMB_AT, self.emb_data)
        m.write(self.EMB_AT + self.EMB_DATA_BYTES, self.emb_lut)
        # the table as the matrix a program reads a row of: its codes, then one scale a row
        m.matrix_turboquant(table, table + "_planes", self.EMB_DATA_BYTES // 2, self.EMB_DATA_BYTES // 2, self.VOCAB, self.H, self.EMB_BITS)
        self.emb_data = self.emb_lut = None
        self.reset()
        self._cpu_experts(progress)
        self._bindings()
        self._card_bindings()
        m.define_programs(self._procedures)
        self.b.release()

    def _named(self, name, card):
        """A buffer's or a table's name on card `card` of a tensor-parallel group: card 0's are the one-card names."""
        return name if card == 0 else "%s_%d" % (name, card)

    def _signs(self):
        return 1.0 - 2.0 * np.unpackbits(np.frombuffer(self.global_["__signs__"]["plane"], dtype=np.uint8),
                                         bitorder="little").astype(np.float64)

    def _buffers(self, card=0):
        m, H = self.m, self.H
        nm = lambda name: self._named(name, card)             # noqa: E731
        signs = self._signs()
        # a row's signs as the rotation's blocks lay them: each block the sign vector's first values
        row = np.concatenate([signs[:w] for w in NU.NC.blocks_or_refuse(H)])
        given = dict(signs=_half(signs[:512]), ones512=_half(np.ones(512)), signs_row=_half(row), ones=_half(np.ones(H)),
                     zeros=_half(np.zeros(H)))
        if self.max_context > self.TAU_FLOOR:      # a full layer's scale past position 8,191, a half a position
            at = np.arange(1, self.max_context + 1, dtype=np.float64)
            given["POSITION_SCALE"] = _half(1.0 + self.TAU_ALPHA * np.log(np.maximum(at / self.TAU_FLOOR, 1.0)))
        at_of = {}
        # ⭐ EACH A VECTOR OF ITS VALUES WHERE nn's VERBS READ IT: nn's typed verbs refuse a buffer nobody typed, so the
        #   buffers of halves are fp16 vectors and embedding_rotated, the embedding's row decoded and still turned — the
        #   program turns it back itself — a tqfp16 one; the signs, the fp32 scores and mixes and the scratch stay buffers,
        #   which the package's verbs read raw (RAW_BUFFERS)
        for name, n in self.BUFS.items():
            if name == "embedding_rotated":
                at_of[name] = m.vector(n // 2, "tqfp16", nm(name), given.get(name))
            elif name in RAW_BUFFERS:
                at_of[name] = m.buffer(n, nm(name), given.get(name))
            else:
                at_of[name] = m.vector(n // 2, "fp16", nm(name), given.get(name))
        made = self._made(card)
        if {k: len(v) for k, v in made.items()} != self.MADE_BYTES:
            raise Refused("the pack's exact records are not the sizes this program was booted for")
        for name, payload in made.items():
            at_of[name] = m.buffer(len(payload), nm(name), payload)
        for name, n in self.STATE.items():
            at_of[name] = m.buffer(n, nm(name))
        for a, at in self.KV_AT.items():           # with a tier, the arena's (▶ `_plan`): the keys and values, or their codes
            up, down = ("key_codes_%d", "value_codes_%d") if self.TIERED else ("keys_%d", "values_%d")
            at_of[up % a] = at + self.KVPLAN.at_up_data
            at_of[down % a] = at + self.KVPLAN.at_down_data
        self.AT_OF = getattr(self, "AT_OF", None) or {}
        self.AT_OF[card] = at_of
        if card:                                   # every other card of a group: its picks; the rest is card 0's
            m.node_array(nm("picks"), self.TOPK)
            return
        self.AT = at_of
        if self.CARDS == 1:
            self.reset()
        m.node_array("picks", self.TOPK)
        m.node_array("HERE", 2)
        m.node_array("PROMPT", max(self.ROWS, 1))   # a prompt chunk's tokens (▶ `_prompt`)
        self._answer_buffers()                      # what `generate` made, the end tokens it watches for
        sampling.buffers(m)

    def plane(self, l, n, which):
        if n in self.MEMBER and self.MEMBER[n][0] in self.LOADED[l]:     # a member of a join: its span of the joined slot
            j, at_d, d_n, at_l, l_n = self.MEMBER[n]
            p = self.PLAN[j]
            at, size = (p.at_up_data + at_d, d_n) if which == "data" else (p.at_down_lut + at_l, l_n)
            return "(nn__element_cache__view %d %d 0 %d %d)" % (l, self.TYPE[j], at, size)
        p = self.PLAN[n]
        at, size = (p.at_up_data, p.up_data) if which == "data" else (p.at_down_lut, p.down_lut)
        return "(nn__element_cache__view %d %d 0 %d %d)" % (l, self.TYPE[n], at, size)

    def _matrix(self, l, n):
        return [self.plane(l, n, "data"), self.plane(l, n, "lut"), int(self.b.record(l, n).d)]

    def _tables(self, card=0):
        """The three tables the model's verbs read: a layer's weights, an application's own memory — its cache and its
        convolutions' inputs — and the work every application shares (▶ the package's contracts/objects/layer.cuh); a
        group's card its own, its share of the heads."""
        m, H = self.m, self.H
        nm = lambda name: self._named(name, card)             # noqa: E731
        absent = [nm("zeros"), nm("zeros"), 16]     # a matrix the layer has no use for: any buffer, a width
        for l in self.run_layers:
            full, names = l in self.FULL, self.names_of(l)
            matrix = lambda n: self._matrix(l, n) if n in names else absent
            matrices = [matrix(n) for n in PROJECTIONS]
            matrices += [matrix(n) for n in FULL[3:5]] if full else [absent] * 2
            matrices += [matrix(n) for n in CONTROLLERS] if self.loops(l) else [absent] * len(CONTROLLERS)
            cells = [c for one in matrices for c in one[:2]]
            cells += [self.plane(l, n, "data") if n in names else nm("zeros")
                      for n in VECTORS + (FULL[:3] if full else SLIDING * 3)]
            cells += [nm("%s_taps_%d" % (key, l)) for key, _ in CONVOLUTIONS]
            cells += [nm("bias_table_%d" % l), nm("attention_query_%d" % l) if l else nm("zeros"), nm("experts_query_%d" % l),
                      nm("message_queries_%d" % l) if self.loops(l) else nm("zeros")]
            cells += [one[2] for one in matrices]
            # it attends the whole context · a block of six begins here · that block's row of the states · the block
            #   states its attention reads — those begun before it — and its experts, its own block's too · the first
            cells += [int(full), int(l % self.BLOCK == 0), l // self.BLOCK, (l + self.BLOCK - 1) // self.BLOCK,
                      l // self.BLOCK + 1, int(l == 0)]
            if len(matrices) != LAYER_MATRICES or len(cells) != LAYER_CELLS:
                raise Refused("layer %d's table is %d cells of %d" % (l, len(cells), LAYER_CELLS))
            m.table(nm("layer_%d" % l), cells)
        m.array(nm("LAYER_TABLES"), [nm("layer_%d" % l) for l in self.run_layers])
        for a in range(self.APPLICATIONS):
            cells = [nm(cell % a) for cell in APPLICATION_CELLS]
            tiered = self.TIERED and self.layer_of(a) in self.FULL
            if tiered:                             # its tiers past the six, its keys and values unread (▶ `_plan`)
                cells[:2] = [nm("zeros"), nm("zeros")]
                cells += [nm(name % a) for name in ("key_codes_%d", "key_scales_%d", "value_codes_%d", "value_scales_%d",
                                                    "fast_keys_%d", "fast_values_%d")]
                cells += [self.FIRST_N, self.HOT, self.TIER_BITS]
            if a in self.KV_APPS:                  # with a tier, its keys and values — or their codes — a slot of the arena's
                i, p, kv = self.KV_APPS.index(a), self.KVPLAN, self.KVPLAN.up_data
                planes = ["(nn__element_cache__view 0 %d %d %d %d)" % (self.T_KV, i, p.at_up_data, kv),
                          "(nn__element_cache__view 0 %d %d %d %d)" % (self.T_KV, i, p.at_down_data, kv)]
                if tiered:
                    cells[6], cells[8] = planes
                else:
                    cells[:2] = planes
            m.table(nm("application_%d" % a), cells)
        m.array(nm("APPLICATION_TABLES"), [nm("application_%d" % a) for a in range(self.APPLICATIONS)])
        scaled_from = self.TAU_FLOOR if self.max_context > self.TAU_FLOOR else self.max_context
        m.table(nm("WORK"), [nm(b) for b in WORK_BUFFERS] + [
            H, self.QHC, self.KVHC, self.AD, self.DREL, self.RANK, self.EXPERTS, self.TOPK, self.CONV_K, self.WINDOW,
            self.max_context, scaled_from,
            float(self.EPSILON), float(self.QK_CLIP), float(self.REL_CLIP), float(self.ROUTE_SCALE), float(math.sqrt(self.DREL)),
            float(1.0 / math.sqrt(self.CONV_K + 1)), float(1.0 / math.sqrt(2 * self.CONV_K + 1))])
        if card == 0:
            m.array("RING_POWERS", self.RING_POW or [0])
        shape = [H, self.QHC, self.KVHC, self.AD, self.DREL, self.RANK, self.EXPERTS, self.TOPK, self.CONV_K, self.WINDOW,
                 self.max_context, scaled_from,
                 float(self.EPSILON), float(self.QK_CLIP), float(self.REL_CLIP), float(self.ROUTE_SCALE), float(math.sqrt(self.DREL)),
                 float(1.0 / math.sqrt(self.CONV_K + 1)), float(1.0 / math.sqrt(2 * self.CONV_K + 1))]
        m.table(nm("WORK_ROWS"), [nm(b) for b in WORK_ROWS_BUFFERS] + shape)      # the chunk's work, laid as WORK
        if self.T_SLICE is not None:               # a slice's chunk's work: its rows of the slice, the rest WORK_ROWS's
            for c in range(self.SLICE_CHUNKS):
                m.table(nm("work_slice_%d" % c), [self._slice_plane(SLICE_OF_ROWS[b], c) if b in SLICE_OF_ROWS else nm(b)
                                                  for b in WORK_ROWS_BUFFERS] + shape)
            m.array(nm("WORK_SLICE"), [nm("work_slice_%d" % c) for c in range(self.SLICE_CHUNKS)])

    def _slice_plane(self, name, chunk=None):
        """A part of the slice (▶ `_plan`'s SLICE) as a plane of its slot — the whole part, or chunk `chunk`'s ROWS rows of it."""
        at, size = self.SLICE[name]
        if chunk is not None:
            size //= self.SLICE_CHUNKS
            at += chunk * size
        return "(nn__element_cache__view 0 %d 0 %d %d)" % (self.T_SLICE, at, size)

    def _slice_vector(self, name):
        """A part of the slice the program reads whole, as a vector of its halves (▶ `_buffers`: nn's typed verbs refuse a
        buffer nobody typed) — every part of Inkling's holds halves."""
        return "(nn__vector__view %s 0 %d nn__vector__datatype__fp16)" % (self._slice_plane(name), self.SLICE[name][1] // 2)

    def _expert_pieces(self, view, l, x, part):
        """Expert `x` of layer `l` as its slot's four pieces (▶ `experts_file`), the runs of the layer `view` it lies in."""
        b, p, out = self.b, self.EPLAN, []
        for rec, data_into, lut_into in ((b.record(l, GU), p.at_up_data, p.at_up_lut),
                                         (b.record(l, DN), p.at_down_data, p.at_down_lut)):
            (d, nd), (s, ns) = rec.expert_spans(x, self.EXPERTS)
            out += [(data_into, view[d:d + nd]), (lut_into, view[s:s + ns])]
        return out

    def _experts_table(self, name, l, signs, zero, scratch, type_id, backing=0, held=None, cpu=False, alone=False):
        """A layer's experts table, ai_thinkingmachines__inkling_2's cells (▶ its contracts/objects/experts.cuh): three
        buffers, the integers, the activation's two caps, the backing — and `held`, a group's card's range of the experts
        (first, count). The arithmetic is the CPU's table's (`cpu`, `CPU_CELL`) or a card's — its experts, its tier, a
        streamed slice — (`CARD_CELL`), one for the machine (▶ `experts_file.arithmetic`); a card whose family answers no
        integer doors names the exact products (the integer doors on nn's generic bodies are 35× the prompt's time on an
        MI50, `MEASURED` measurements/2026-12-08_inkling_int8_card_node03.md). `alone`: a table whose worker computes every
        pick it is handed — a streamed slice's — sums them itself, A's products never apart (▶ EXPERTS_APART)."""
        e = self.EPLAN
        cell = self.CPU_CELL if cpu else self.CARD_CELL
        self.m.table(name, [signs, zero, scratch, l, type_id, e.at_up_lut, e.at_down_data, e.at_down_lut,
                            self.H, self.INTER, self.EXPERTS, self.TOPK, int(self.b.record(l, GU).d),
                            3 if alone and cell == 4 else cell,
                            self.GATE_CAP, self.UP_CAP, backing]
                     + list(held or ()))

    def _card_experts(self, progress, card=0):
        """Every layer's experts on the card — a group's card its range of them, the experts numbered from its share's
        first — and each layer's experts table there."""
        m, e, layers = self.m, self.EPLAN, self.run_layers
        nm = lambda name: self._named(name, card)             # noqa: E731
        first = card * self.EC
        loader = m.loader()
        for i, l in enumerate(layers):
            loader.layer_width(l, self.T_EXPERTS, self.EC)
            for x in range(first, first + self.EC):
                loader.load_expert(self.b, e, self.T_EXPERTS, l, x, self.EXPERTS, slot=x - first)
            if progress:
                progress(i + 1, len(layers), "experts" if self.CARDS == 1 else "card %d's experts" % card)
        if loader.handed() != 0:
            raise Refused("%d expert slots were reserved and never published" % loader.handed())
        for l in layers:
            self._experts_table(nm("exk%d" % l), l, nm("signs"), nm("zeros"), nm("experts_scratch"), self.T_EXPERTS,
                                held=(first, self.EC) if self.CARDS > 1 else None)
        if self.CARDS > 1:
            m.array(nm("EXPERTS_CARD"), [nm("exk%d" % l) for l in layers])
        if self.CARDS > 1 and self.T_SLICE is not None:   # a slice's: the card's experts, the scratch over all its rows
            for l in layers:
                self._experts_table(nm("exs%d" % l), l, nm("signs"), nm("zeros"), self._slice_plane("scratch"), self.T_EXPERTS,
                                    held=(first, self.EC))
            m.array(nm("EXPERTS_SLICE"), [nm("exs%d" % l) for l in layers])
            m.bind_values({nm(name.upper() + "_S"): self._slice_vector(name) for name in SLICE_PARTS})

    def _cpu_experts(self, progress):
        """The CPU worker: every layer's experts in its memory, or a cache of them read from their file; the
        hand-off's buffers and each layer's experts table. Where the card holds the experts, its buffers alone."""
        m, H, e = self.m, self.H, self.EPLAN
        layers = self.run_layers
        backing = self._backing = {}
        if self.EXPERTS_ON == "card":
            pass
        elif self.EXPERTS_FROM == "disk":
            backing = self._backing = experts_file.cache_experts(m, self.b, [(self.CPU, 0, 1)], e, layers, self.EXPERTS, self.experts_dir,
                                                 self._expert_pieces, layers, progress=progress)
        else:
            # each CPU worker its share — every expert on one, a socket's range with `experts_sockets` — a layer at a time
            #   for all of them, so a layer's file is read once; an expert's slot its number past its share's first
            loaders = {}
            for s in range(self.SOCKETS):
                m.act_as(self.CPU + s)
                loaders[s] = m.loader()
            self.SRC = {}                          # every expert's address in the CPU's memory: what a card's tier copies
            for i, l in enumerate(layers):
                self.SRC[l] = []
                for s, (first, count) in enumerate(self.SHARES):
                    m.act_as(self.CPU + s)
                    loaders[s].layer_width(l, 0, count)
                    self.SRC[l] += [loaders[s].load_expert(self.b, e, 0, l, x, self.EXPERTS, slot=x - first)
                                    for x in range(first, first + count)]
                if progress:
                    progress(i + 1, len(layers), "experts")
            for s in range(self.SOCKETS):
                m.act_as(self.CPU + s)
                if loaders[s].handed() != 0:
                    raise Refused("%d expert slots were reserved and never published" % loaders[s].handed())
        given = dict(cpu_signs=_half(self._signs()[:512]), cpu_zeros=_half(np.zeros(H)))
        self.CPU_AT = {}
        for s, (first, count) in enumerate(self.SHARES):
            m.act_as(self.CPU + s)
            nm = lambda name: self._socket_name(name, s)      # noqa: E731
            for name, n in self.CPU_BUFS.items():      # c_emb the embedding's row, decoded and still turned: a vector
                at = (m.vector(n // 2, "tqfp16", nm(name), given.get(name)) if name == "c_emb"
                      else m.buffer(n, nm(name), given.get(name)))
                if s == 0:
                    self.CPU_AT[name] = at
            for l in layers:
                self._experts_table(nm("exc%d" % l), l, nm("cpu_signs"), nm("cpu_zeros"), nm("cpu_scratch"), 0,
                                    backing.get((self.CPU, l), 0), cpu=True,
                                    held=(first, count) if self.SOCKETS > 1 else None)
            m.array(nm("EXPERTS_CPU"), [nm("exc%d" % l) for l in layers])
        if self.SOCKETS > 1:                       # a socket's names, the program's arrays indexed by its worker past CPU
            for array, name in (("SOCKET_HANDED_INPUT", "cpu_handed_input"), ("SOCKET_ROUTED", "cpu_routed"), ("SOCKET_HANDED_INPUTS", "cpu_handed_inputs"),
                                ("SOCKET_ROUTED_ROWS", "cpu_routed_rows"), ("SOCKET_EXPERTS", "EXPERTS_CPU")):
                m.array(array, [self._socket_name(name, s) for s in range(self.SOCKETS)])
        if self.CARD_TIER and self.EXPERTS_FROM != "disk":   # from the disk the tier reads the cache's slots (NN-164)
            for l in layers:
                m.array("src%d" % l, self.SRC[l])
        m.act_as(CARD)
        if self.CARDS == 1:                        # a group's cards each have their own (▶ `_card_experts`)
            m.array("EXPERTS_CARD", ["exk%d" % l if self.EXPERTS_ON == "card" else 0 for l in layers])

    @staticmethod
    def _socket_name(name, s):
        """A CPU worker's buffer's or table's name on socket `s` (`experts_sockets`): the first socket's are the one CPU
        worker's names."""
        return name if s == 0 else "%s_%d" % (name, s)

    def _tier(self):
        """The card's tier (▶ nn's `nn__expert_tier`, `card_experts_gb`): each layer's experts table over its slots, a
        position's and a chunk's alike, with the card's experts' scratch; the tier, fed from the CPU's memory — an
        expert's place in RAM, or the disk's cache there — its binding, and the prompt's threshold: `card_line`, or
        measured here, a promotion's copy against the CPU's rows verb over a chunk (▶ `expert_tier.calibrate`)."""
        m, e, layers = self.m, self.EPLAN, self.run_layers
        m.act_as(CARD)
        for l in layers:
            self._experts_table("ext%d" % l, l, "signs", "zeros", "experts_scratch", self.T_CEXP)
        m.array("EXPERTS_TIER", ["ext%d" % l for l in layers])
        if self.T_SLICE is not None:               # a slice's: the experts' scratch over all its rows
            for l in layers:
                self._experts_table("exs%d" % l, l, "signs", "zeros", self._slice_plane("scratch"), self.T_CEXP, alone=True)
            m.array("EXPERTS_SLICE", ["exs%d" % l for l in layers])
        disk = self.EXPERTS_FROM == "disk"
        streamed = dict(stream=self.T_STREAM) if self.T_STREAM is not None else {}
        if disk and self.T_STREAM is not None:     # an expert a slice picks that the cache lacks read from its layer's file
            streamed["backings"] = {l: self._backing[(self.CPU, l)] for l in layers}
        expert_tier.tier(m, "tier_card", self.T_CEXP, self.EXPERTS, self.TOPK, self.H, self.INTER, e, self.LAYERS,
                         None if disk else {l: "src%d" % l for l in layers}, landing=self.CARD_LANDING,
                         slots=dict(worker=self.CPU, type=0) if disk else None, **streamed)
        expert_tier.bind(m, {CARD: "tier_card"}, len(self.workers()))
        picks_at = (2 * (self.H + 16) + 7) & ~7     # the package's HAND__PICKS
        if self.ROWS:
            self.CALIBRATION = expert_tier.calibrate(
                m, CARD, self.CPU, self.AT["experts_scratch"], e.slot_bytes, self.CPU_AT["cpu_handed_inputs"], self.HANDED_INPUT_ROW, 2 * self.H,
                picks_at, self.TOPK, self.EXPERTS,
                lambda n: "(ai_thinkingmachines__inkling_2__experts_rows cpu_handed_inputs %d exc%d cpu_routed_rows)" % (n, layers[0]),
                self.ROWS, fixed=self.CARD_LINE)
        else:                                      # no prompt as rows: no chunk is noted
            m.must("(sys__closure_bindings__add %d '%s %d)" % (m.env, expert_tier.THRESHOLD, 1), "the promotion threshold",
                   "sys__value_true")
        m.act_as(CARD)

    def _bindings(self):
        H = self.H
        plane = lambda at, n: "(nn__element_cache__view 0 %d 0 %d %d)" % (self.T_GLOBAL["head"], at, n)
        hp = self.GLOBAL["head"]
        values = dict(
            HIDDEN=H, VOCAB=self.VOCAB, EPSILON=self.EPSILON, LAYERS=self.LAYERS, LOOP_FROM=self.LOOP_FROM,
            LOOP_TO=self.LOOP_TO, HIDDEN_BYTES=2 * H, HANDED_INPUT_BYTES=2 * (H + 16), RING_STEPS=len(self.RING_POW),
            STOPS=STOPS_MOST, SEEN=sampling.SEEN, EXPERTS_ON_CARD=self.EXPERTS_ON == "card", CARD=CARD, CPU=self.CPU,
            LOGIT_CAP=self.LOGIT_CAP, LOGIT_CAP_INVERSE=1.0 / self.LOGIT_CAP, EMBEDDING_HALVES=self.EMB_ROW_BYTES // 2,
            EMBEDDING_SCALES=self.EMB_DATA_BYTES // 2, EMBEDDING_BITS=self.EMB_BITS,
            HEAD_CODES=plane(hp.at_up_data, hp.up_data), HEAD_SCALES=plane(hp.at_down_lut, hp.down_lut),
            HEAD_BITS=self.HEAD_BITS, EMBED_ON_CPU=bool(self.EMBED_CPU), STATES_ROWS=STATES_ROWS,
            STATES_HALVES=STATES_ROWS * H, HANDED_INPUT_ROW_BYTES=self.HANDED_INPUT_ROW, CARD_TIER=self.CARD_TIER,
            HANDED_INPUT_PICKS_AT=(2 * (H + 16) + 7) & ~7, STREAM=self.T_SLICE is not None, NOTE_STREAM=expert_tier.NOTE_STREAM,
            SOCKETS=self.SOCKETS, EXPERTS_APART=self.EXPERTS_APART,
            # a worker's products apart, a position's and a row's (▶ EXPERTS_APART): what the card copies of the CPU's answer
            PRODUCTS_BYTES=4 * self.TOPK * H, PRODUCTS_ROW_BYTES=4 * self.TOPK * H)
        if self.T_SLICE is not None and self.CARDS == 1:   # the slice's parts the program reads whole (▶ inkling2.lisp
            values.update(**{name.upper() + "_S": self._slice_vector(name) for name in SLICE_PARTS})  # `rows_slice`)
        self.m.bind_values(values)
        if self.EMBED_CPU:
            self.m.node_array("EMB_TOK", 1)       # the token whose row the CPU decodes

    def _card_bindings(self):
        """What lisp/inkling2_tp.lisp reads besides: the group, a position's applications laid out — the layer each is
        of, where it is told what the pass before saw, what comes before it — and each card's names in arrays indexed by
        its worker."""
        m, P, A = self.m, self.CARDS, self.APPLICATIONS
        span = self.LOOP_TO - self.LOOP_FROM
        m.bind_values(dict(CARDS=P, GROUP=self.GROUP, APPLICATIONS=A))
        m.array("TP_LAYER", [self.layer_of(a) for a in range(A)])
        m.array("TP_MESSAGES", [int(self.LOOP_FROM + span <= a < self.LOOP_FROM + self.PASSES * span) for a in range(A)])
        # before the loop's first application its start is kept; before a second or third pass's, the pass before
        #   hands on what it saw and the stream is the loop's start again (▶ inkling2.lisp `position`, `pass`)
        m.array("TP_STEP", [1 if a == self.LOOP_FROM else 2 if a in [self.LOOP_FROM + p * span for p in range(1, self.PASSES)]
                            else 0 for a in range(A)])
        m.node_array("TP_POS", 2)
        m.node_array("TP_N", 1)
        for name in ("TP_A", "TP_R", "TP_ASKED"):
            m.node_array(name, P)
        names = ("stream", "loop_start", "states", "pass_states", "ones", "handed_input", "picks", "routed", "WORK", "LAYER_TABLES",
                 "APPLICATION_TABLES", "EXPERTS_CARD", "stream_rows", "loop_start_rows", "states_rows", "pass_states_rows",
                 "handed_inputs", "routed_rows", "WORK_ROWS")
        if self.T_SLICE is not None:               # a slice: each card's parts of it, its chunks' work, its experts tables
            names += tuple(name.upper() + "_S" for name in SLICE_PARTS) + ("WORK_SLICE", "EXPERTS_SLICE")
            m.node_array("TP_SLICE", 4)            # the slice's chunks, its last chunk's rows, a chunk's rows, all its rows
            m.node_array("TP_C", P)                # the chunk a card's closure form is at
        for of in names:
            m.array(of.upper() + "_OF", [self._named(of, k) for k in range(P)])

    def _procedures(self):
        """The program: `lisp/inkling2.lisp` — over several cards `lisp/inkling2_tp.lisp` after it — and the closure forms
        the card hands the CPU (▶ `Machine.define_programs`)."""
        self.m.load_source(self.folder.program("inkling2"))
        if self.CARDS > 1:
            self.m.load_source(self.folder.program("inkling2_tp"))
            self.m.worker_moved = {1: self.CPU}            # the CPU's file's worker 1 the CPU, after a group's cards
        self.m.load_source(self.folder.program("inkling2_cpu"))
        self.m.load_source(self.folder.program("sampling"))
        self.m.load_source(self.folder.program("generate"))

    # ── a position ──────────────────────────────────────────────────────────────────────────────────────────────────
    # ── a conversation's state ──────────────────────────────────────────────────────────────────────────────────────
    active_lora = None                             # no adapter: the session's `_activate` loads none

    def load_lora(self, name):
        if name is not None:
            raise Refused("Inkling 2 has no LoRA overlays in this runtime yet")
        return 0.0

    def unload_lora(self):
        pass

    def lora_identity(self):
        return None

    def state_regions(self, length, where=None):
        """(address, bytes) of everything a conversation of `length` positions has written: each application's keys and
        values — a full layer's `length` rows, a sliding one's ring as far as it is filled — and its convolutions'
        inputs. `where`: each buffer's address by name — the load's by default; zeros answer the sizes before the boot."""
        at = self.AT if where is None else where
        KVW, KVH, out = self.KVH * self.AD, self.KVH, []
        base = 0 if length < 1 else (0 if length - 1 < 2 * self.HOT else self.HOT * ((length - 1 - self.HOT) // self.HOT))
        for a in range(self.APPLICATIONS):
            full = self.layer_of(a) in self.FULL
            if full and self.TIERED:               # its codes and scales to `length`, its first rows, its hot window's
                for kind in ("key", "value"):
                    fast = at["fast_%ss_%d" % (kind, a)]
                    out += [(at["%s_codes_%d" % (kind, a)], length * self.TIER_ROW),
                            (at["%s_scales_%d" % (kind, a)], length * KVH * 2),
                            (fast, min(length, self.FIRST_N) * KVW * 2),
                            (fast + self.FIRST_N * KVW * 2 if fast else 0, (length - base) * KVW * 2)]
            else:
                rows = length if full else min(length, self.WINDOW)
                out += [(at["keys_%d" % a], rows * KVW * 2), (at["values_%d" % a], rows * KVW * 2)]
            out += [(at[k % a], self.STATE[k % a] if length else 0)
                    for k in ("key_history_%d", "value_history_%d", "attention_history_%d", "experts_history_%d")]
        return out

    def reset(self):
        """A new conversation: the convolutions' inputs zeroed — a position reads no key or value before its own, on
        every card of a group — and every lent slot the tier's again."""
        m, was = self.m, self.m.worker
        for k, at in sorted(getattr(self, "AT_OF", {0: self.AT}).items()):
            if self.CARDS > 1:
                m.act_as(k)
            for name, n in self.STATE.items():
                if "history" in name:
                    m.zero(at[name], n)
        if self.CARDS > 1:
            m.act_as(was)
        self._room(0, exact=True)

    def state_write(self, length, blobs):
        """A conversation's state, as `state_regions` lays it out, written back — its rows withheld from the tier first."""
        self._room(length, exact=True)
        for (at, _), blob in zip([r for r in self.state_regions(length) if r[1]], blobs):
            self.m.write(at, blob)

    # ── the full layers' unreached rows lent to the tier (NN-93) ───────────────────────────────────────────────────
    # ⚖ 2026-10-17: *"progressively shrink the l1 cache as the context grows, maybe in chunks of 8k tokens"* — as Qwen's
    # (▶ qwen3_5.py `_lend`). A full layer writes row `pos` and reads `pos + 1` rows, so the rows past a conversation's
    # length are memory nothing reads: the tier holds experts there, slots numbered from each region's end, and gives
    # back LEND_CHUNK rows' worth before a conversation reaches them — `_room` before every write, and when a
    # conversation comes onto the card (`reset`, `state_write`) the slots its length leaves are lent again.
    LEND_CHUNK = 8192

    def _lend(self):
        """The tier lent every full application's keys' and values' tail — the regions' ends on the slots' alignment, each
        `depth` slots deep — then all of them live, the cache holding nothing yet."""
        L, b = self.LEND, self.EPLAN.slot_bytes
        if L is None:
            return
        starts = [self.AT[k % a] for a in self.KV_APPS
                  for k in (("key_codes_%d", "value_codes_%d") if self.TIERED else ("keys_%d", "values_%d"))]
        ends = [(s + self.max_context * L["row"]) // 4096 * 4096 for s in starts]
        depth = min((e - (s + 4095) // 4096 * 4096) // b for s, e in zip(starts, ends))
        if depth <= 0:
            self.LEND = None
            return
        m = self.m
        was = m.worker
        m.act_as(CARD)
        m.node_array("lend_ends", len(ends))
        for at in range(0, len(ends), 100):
            m.must("(begin %s (< 0 1))" % " ".join("(sys__node_array__set lend_ends %d %d)" % (i, v)
                                                     for i, v in enumerate(ends[at:at + 100], at)),
                   "the array lend_ends", "sys__value_true")
        m.must("(nn__element_cache__borrow %d %d lend_ends)" % (self.T_CEXP, depth), "the cache's rows lent to the tier")
        m.act_as(was)
        self.LENT_GB = depth * len(ends) * b / 2 ** 30
        L.update(starts=starts, ends=ends, depth=depth, live=0, until=-1)
        self._room(0, exact=True)

    def _room(self, n, exact=False):
        """The cache's first `n` positions free to be written: the lent slots in their rows withheld — the rows rounded up
        to LEND_CHUNK, so the tier gives way a chunk at a time. `exact`: set for a conversation of `n` positions coming
        onto the card, the slots past its rows lent again."""
        L = self.LEND
        if L is None or "starts" not in L or (not exact and n <= L["until"]):
            return
        rows = -(-max(0, n) // self.LEND_CHUNK) * self.LEND_CHUNK
        b, need = self.EPLAN.slot_bytes, rows * L["row"]
        deep = max(0, min(L["depth"], min((e - s - need) // b for s, e in zip(L["starts"], L["ends"]))))
        live = deep * len(L["ends"])
        if live != L["live"]:
            was = self.m.worker
            self.m.act_as(CARD)
            got = self.m.must("(nn__element_cache__borrowed_in_use %d %d %s)" % (self.T_CEXP, live, expert_tier.BINDING), "the tier's lent slots")
            self.m.act_as(was)
            if got != live:
                raise Refused("the tier holds %d lent slots, not %d" % (got, live))
            L["live"] = live
        free = min(e - deep * b - s for s, e in zip(L["starts"], L["ends"]))
        L["until"] = min(self.max_context, free // L["row"])

    def lent(self):
        """The cache's rows lent to the tier now: (slots live, GB), or None where the tier is lent none."""
        L = self.LEND
        return None if L is None or "live" not in L else (L["live"], L["live"] * self.EPLAN.slot_bytes / 2 ** 30)

    # ── a position ──────────────────────────────────────────────────────────────────────────────────────────────────
    def step(self, token, pos, greedy=True, sample=None, lag=0, head=None):
        """One position: the token in, the next token out — greedy, or drawn on the card by `sample` (a `sampling.head`)
        — or the logits left for a sampler on the host (answers None). `head` replaces all three: False a prompt's inner
        position, which has none."""
        if pos >= self.max_context:
            raise Refused("position %d is past the context of %d" % (pos, self.max_context))
        self._room(pos + 1)
        if lag:
            raise Refused("a position of this model is its own place in the conversation: no lag")
        end = "(type stream)" if head is False else head or sample or ("(head)" if greedy else "(head_logits)")
        got = self._run("(begin (position %d %d) %s)" % (token, pos, end), "position %d" % pos)
        return got if (greedy or sample) and head is None else None

    def generate(self, token, pos, n, stop=(), sampler=None, lag=0):
        """`Generates.generate`, the rows its tokens write withheld from the tier first."""
        self._room(pos + min(n, GENERATE_MOST) + 2)
        return Generates.generate(self, token, pos, n, stop, sampler, lag)

    def _run(self, text, what):
        """A program's answer, run with every worker standing: a layer's experts are handed the CPU
        (`sys__scheduler__add`), and a program that does not stand them would find its worker never started."""
        return self.m.grid(text)[1]

    def _prompt(self, tokens):
        """A prompt chunk's tokens into PROMPT, which `embed_rows` reads — sixty-four to a program, as a program is one
        form and a form must fit one of the heap's chunks."""
        for at in range(0, len(tokens), 64):
            self.m.must("(begin %s 0)" % " ".join("(sys__node_array__set PROMPT %d %d)" % (i, t)
                                                  for i, t in enumerate(tokens[at:at + 64], at)), "the prompt's tokens")

    def prefill(self, tokens, first, greedy=True, sample=None, **_):
        """Positions `first ..` for `tokens`, read as rows a chunk of ROWS at a time — or a position at a time where ROWS
        is 0; the next token from the last."""
        tokens = [int(t) for t in tokens]
        if first + len(tokens) > self.max_context:
            raise Refused("positions to %d are past the context of %d" % (first + len(tokens), self.max_context))
        self._room(first + len(tokens))
        if not self.ROWS:
            for i, t in enumerate(tokens[:-1]):
                self.step(t, first + i, head=False)
            return self.step(tokens[-1], first + len(tokens) - 1, greedy, sample)
        end = sample or ("(head)" if greedy else "(head_logits)")
        if self.T_SLICE is not None:
            return self._prefill_streamed(tokens, first, end, greedy or sample)
        got = None
        for at in range(0, len(tokens), self.ROWS):
            chunk = tokens[at:at + self.ROWS]
            self._prompt(chunk)
            last = at + len(chunk) == len(tokens)
            got = self._run("(begin (rows %d %d) %s)" % (first + at, len(chunk), end if last else "(type stream)"),
                            "positions %d to %d" % (first + at, first + at + len(chunk) - 1))
            progress.read(at + len(chunk))
        return got if greedy or sample else None

    def _prefill_streamed(self, tokens, first, end, answers):
        """⭐ A PROMPT READ LAYER-MAJOR (`stream`, NN-226) — `prefill`'s: a slice of SLICE_CHUNKS chunks at a time, its chunks'
        embeddings into the slice, then every application once over the slice (▶ inkling2.lisp `rows_slice`); the next
        token from the last row."""
        w, got = self.ROWS, None
        span = w * self.SLICE_CHUNKS
        for s0 in range(0, len(tokens), span):
            part = tokens[s0:s0 + span]
            k = -(-len(part) // w)
            for c in range(k):
                chunk = part[c * w:(c + 1) * w]
                self._prompt(chunk)
                self._run("(embed_slice %d %d)" % (c * w, len(chunk)), "the slice's embeddings")
            last_n = len(part) - (k - 1) * w
            last = s0 + span >= len(tokens)
            got = self._run("(begin (rows_slice %d %d %d %d) %s)" % (first + s0, k, last_n, w, end if last else "(type stream)"),
                            "the slice from %d" % (first + s0))
            progress.read(s0 + len(part))
        return got if answers else None

    def logits(self):
        return np.frombuffer(self.m.read(self.AT["logits_h"], self.VOCAB * 2), dtype="<f2").astype(np.float32)
