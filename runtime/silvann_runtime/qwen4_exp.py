"""QWEN3.8-FLASH-NEXT (`qwen4_exp`) — DeltaNet and Qwen Sparse Attention, four residual streams through a gated residual,
512 experts of 640 and a shared one, an n-gram embedding at its second layer — the matrices on the card, the routed experts
on the CPU (NN-141).

⛳ THE PROGRAM, ITS SITES ai_qwen_4's VERBS OR nn's WORDS (▶ src/docs/design/qwen4_exp.md ③): `lisp/qwen4_exp.lisp`'s
sites over each layer's table are ai_qwen_4's verbs (`verbs`, the default) or the nn words each verb launches, in the same
order. A prompt is read a CHUNK at a time, a layer at a time:
each row's mixer as a position runs it, then the chunk's router picks into its handed inputs' rows and the CPU's routed experts over
them once, expert-major (ai_qwen_3's `experts_rows`). This class makes what the program reads — the collections, the load,
the buffers, the tables, the names (`_bindings`) — and the host's part of a chunk: its n-gram rows
(`ngram_qwen4.NGram`, from the pack's `ngram/`) written into `ngram_rows` before it runs. A position reads its own rows in the
program (nn's `nn__matrix__engram_lookup`, ▶ `_ngram_table`).

A conversation's STATE is the DeltaNet layers' fp32 state and conv window, the attention layers' keys and values and
their indexer's keys (a position's, and a block's of RATIO positions), and the n-gram layer's normed values, a position
each. Qwen Sparse Attention's indexer is ai_qwen_4's verbs': up to 2,051 positions a query chooses every block, past
that its best 512 blocks and its unfinished block's positions (▶ ai_qwen_4's contracts/objects/layer.cuh); the program's
words (`verbs` false) hold the context below 2,048.
"""
import contextlib
import os
import pickle
import re
import threading

import numpy as np

from . import expert_tier, experts_file, progress, ram_table
from .generate import GENERATE_MOST, STOPS_MOST, Generates
from .machine import OPENCL_FAMILIES
from .model_folder import NL, NoRoom, Refused
from .ngram_qwen4 import NGram

import nn_compressor as NC        # noqa: E402  (python/ on the path, as model_folder puts it)
import nn_unpack_model as NU      # noqa: E402

GU, DN = NL.GATE_UP, NL.DOWN
CARD = 0                  # the card whose worker runs the host's programs: another card's sections are handed it
# ⭐ THE CPU WORKER'S SPARE BUFFERS A CLASS (the Precision, 12-02): 6 since NN-141, its largest class Flash-Next's 192 MB prompt scratch —
#   1.15 GB of spares beside the one it needs, held through every decode. One: `MEASURED` the Precision 12-02 (measurements/
#   2026-12-02_cpu_pool_spares_precision.md), Flash-Next's HF, rows and 100k prompt and Inkling's rows and decode on it
CPU_SPARES = 1
# Flash-Next's, and Qwen 4's: the same architecture at its own sizes, every one read from the config
ARCHITECTURES = ("qwen4_exp_text", "qwen4_moe_text")
QSA_ALL = 2048            # positions at which QSA chooses every block — the indexer's budget, its unfinished block aside
CARD_FROM = 128           # a prompt's chunk from which its experts are the card's (▶ `prompt_on`)
# a slice's buffers that are parts of its slot on one card (▶ `_plan`): its rows' and the experts' scratch over them
# the buffers the boot leaves untyped (▶ `_buffers`): the signs, the fp32 carriers and the package's scratch
RAW_BUFFERS = frozenset(("signs", "ones512", "rv", "res", "angles", "angles_rows", "streams", "gate_streams", "streams_rows", "gated_values", "injection_mix", "mix_add", "mix_difference", "injection_mix_rows",
                         "ngram_key_value", "attention_scores", "attention_scores_rows", "layer_scratch", "rows_scratch", "card_experts_rows_scratch", "card_experts_scratch",
                         "card_products", "cpu_products", "second_socket_products"))
SLICE_PARTS = ("streams_rows", "ngram_rows", "handed_inputs", "expert_input_rows", "expert_input_rotated_rows", "expert_injection_rows", "shared_output_rows", "routed_rows", "card_experts_rows_scratch")


def _unseated(name):
    """A buffer's name without a seat's suffix (▶ `Qwen4Exp.seat_name`): seat 2's `streams_s2` is `streams`."""
    return re.sub(r"_s[0-9]+$", "", name)


def _half(a):
    return np.asarray(a, dtype="<f2").tobytes()


def _f32(a):
    return np.asarray(a, dtype="<f4").tobytes()


class _PromptNgrams:
    """⭐ A PROMPT'S N-GRAM ROWS READ A PART AHEAD, AND ONCE FOR A GROUP: part `a`'s rows (its `span` positions, the two
    tokens before it included in `seen`), as halves for its `ngram_rows` — the next part's read on a thread of its own while the
    cards compute this one, and every card of a group (▶ `_in_group`) given the rows the first to ask read. `MEASURED`
    node03 2026-12-01 (measurements/2026-12-01_flash_next_idle_node03.md): read between the slices of a 20k prompt from the
    disk, the cards idle 4 × ~1 s, each card of a group reading the same rows. `takers` cards take each part: it is let go
    once they have."""

    def __init__(self, ng, span, takers):
        from concurrent.futures import ThreadPoolExecutor
        self.ng, self.span, self.takers = ng, span, takers
        self.pool = ThreadPoolExecutor(max_workers=1)    # not the table's own pool, which `rows` waits on
        self.lock = threading.Lock()
        self.parts = {}                                  # a: [seen, its rows' future, the cards that took it]

    def _read(self, seen):
        return _half(self.ng.rows(self.ng.chunk_ids(seen, 2, len(seen) - 2)))

    def _ask(self, a, seen):
        with self.lock:
            part = self.parts.get(a)
            if part is None:
                part = self.parts[a] = [seen, self.pool.submit(self._read, seen), 0]
            return part

    def rows(self, a, seen, after):
        """Part `a`'s rows over `seen`; `after` the next part's `seen`, read now (None at the last). A card whose tokens
        before the part are not those the first asked with reads its own."""
        part = self._ask(a, seen)
        if after is not None:
            self._ask(a + self.span, after)
        if part[0] != seen:
            return self._read(seen)
        out = part[1].result()
        with self.lock:
            part[2] += 1
            if part[2] >= self.takers:
                self.parts.pop(a, None)
        return out

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


SITES = ("attn_hyper_connection", "mlp_hyper_connection")
GATED = ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight", "block_inject_weight.weight")
DELTANET = ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.in_proj_a.weight",
            "linear_attn.in_proj_b.weight", "linear_attn.conv1d.weight", "linear_attn.A_log", "linear_attn.dt_bias",
            "linear_attn.norm.weight", "linear_attn.out_proj.weight")
ATTENTION = ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
             "self_attn.q_norm.weight", "self_attn.k_norm.weight",
             "self_attn.indexer.index_qk_proj.weight", "self_attn.indexer.q_layernorm.weight",
             "self_attn.indexer.k_layernorm.weight")
NGRAM = ("ple.key_proj.weight", "ple.value_proj.weight", "ple.norm_conv.weight")
MOE = ("mlp.gate.weight", "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
       "mlp.shared_expert.down_proj.weight", "mlp.shared_expert_gate.weight")

# a layer's table: a matrix three cells (codes, scales, bits), a norm or a vector one, a buffer's name one
MATRIX, ONE = 3, 1
CELLS = [("MIXER_NORM", SITES[0] + ".hc_norm.weight", ONE), ("MIXER_DOWN", SITES[0] + ".input_mix_weight_down.weight", MATRIX),
         ("MIXER_UP", SITES[0] + ".input_mix_weight_up.weight", MATRIX), ("MIXER_INJECT", SITES[0] + ".block_inject_weight.weight", MATRIX),
         ("EXPERTS_NORM", SITES[1] + ".hc_norm.weight", ONE), ("EXPERTS_DOWN", SITES[1] + ".input_mix_weight_down.weight", MATRIX),
         ("EXPERTS_UP", SITES[1] + ".input_mix_weight_up.weight", MATRIX), ("EXPERTS_INJECT", SITES[1] + ".block_inject_weight.weight", MATRIX),
         ("DELTANET_QKV", DELTANET[0], MATRIX), ("DELTANET_Z", DELTANET[1], MATRIX), ("DELTANET_A", DELTANET[2], MATRIX), ("DELTANET_B", DELTANET[3], MATRIX),
         ("DELTANET_CONVOLUTION", DELTANET[4], ONE), ("DELTANET_A_LOG", DELTANET[5], ONE), ("DELTANET_DT_BIAS", DELTANET[6], ONE), ("DELTANET_NORM", DELTANET[7], ONE),
         ("DELTANET_OUT", DELTANET[8], MATRIX),
         ("QUERY", ATTENTION[0], MATRIX), ("KEY", ATTENTION[1], MATRIX), ("VALUE", ATTENTION[2], MATRIX), ("OUTPUT", ATTENTION[3], MATRIX),
         ("QUERY_NORM", ATTENTION[4], ONE), ("KEY_NORM", ATTENTION[5], ONE),
         ("NGRAM_KEY", NGRAM[0], MATRIX), ("NGRAM_VALUE", NGRAM[1], MATRIX), ("NGRAM_NORM", NGRAM[2], ONE), ("NGRAM_GATE", None, ONE), ("NGRAM_TAP", None, 4),
         ("ROUTER", MOE[0], MATRIX), ("SHARED_GATE", MOE[1], MATRIX), ("SHARED_UP", MOE[2], MATRIX), ("SHARED_DOWN", MOE[3], MATRIX),
         ("SHARED_EXPERT_GATE", MOE[4], MATRIX),
         ("INDEXER", ATTENTION[6], MATRIX), ("INDEXER_QUERY_NORM", ATTENTION[7], ONE), ("INDEXER_KEY_NORM", ATTENTION[8], ONE)]
AT = {}
_n = 0
for _k, _name, _w in CELLS:
    AT[_k] = _n
    _n += _w
TABLE_CELLS = _n


# ⭐ THE ROWS PAST THE INDEXER'S WINDOW A CHUNK'S ATTENTION TAKES AT ONCE (NN-234, ▶ ai_qwen_4's `attention_rows`): their
#   keys and values gathered, 4.2 MB a row — the card's room for this many beside the chunk's
SPARSE_ROWS = 16

class Qwen4Exp(Generates):
    PROGRAM = ("qwen4_exp", "qwen4_exp_cpu", "generate")   # the pack's lisp/ files (▶ `ModelFolder.program`)
    BINDINGS = 1024
    CARDS_ARE_SEATS = True                     # several cards a conversation each, the boot's multi_user (▶ with_cards)
    # what its process holds beside its experts in RAM, for the autotune's RAM rule (▶ `experts_file.in_ram`): `MEASURED`
    #   node03 2026-11-09 (one MI50, the experts in RAM, the boot's peak of anonymous memory less the experts' 56.53 GiB),
    #   3.62 GiB at 4,096 positions and 3.57 at 196,608 — its CPU worker's pool, the embedding in RAM, the load's own —
    #   against `OWN`'s 2; 4 GiB, a CUDA card's host memory beside it (the precision's 62 GB boot was OOM-killed at 2)
    HOST_OWN = 4 << 30

    @staticmethod
    def longest_context(config):
        """The longest conversation this program holds (▶ autotune's `model_length`): the model's own — QSA's indexer is
        ai_qwen_4's verbs' (`verbs`, the default)."""
        c = config.get("text_config", config)
        return int(c.get("max_position_embeddings", QSA_ALL))

    def __init__(self, folder, machine, max_context=2048, experts_from="auto", experts_dir=None, experts_ram_gb=None,
                 experts_ahead="auto", chunk=512, experts_int8=None, sockets=1, verbs=True, rows_from=8, seats=1,
                 cards=None, prompt_on="auto", card_from=CARD_FROM, card_experts_gb=0, card_landing=1, layers=None,
                 ngram_from="auto", stream=False, tensor_parallel=1, lend_cache=True, experts_sockets=1):
        if folder.architecture not in ARCHITECTURES:
            raise Refused("%s is a %r model, not one of %s" % (folder.path, folder.architecture, ARCHITECTURES))
        if max_context > QSA_ALL and not verbs:
            raise Refused("max_context %d: past %d positions Qwen Sparse Attention chooses which blocks to attend, and its "
                          "indexer is ai_qwen_4's verbs' — verbs true" % (max_context, QSA_ALL))
        c, b = folder.config, folder.bundle
        self.folder, self.m, self.b, self.max_context = folder, machine, b, max_context
        self.H, self.LAYERS, self.HC = c["hidden_size"], c["num_hidden_layers"], c["hc_count"]
        self.S = self.HC * self.H
        self.KH, self.VH, self.LD = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"]
        self.KEY, self.VAL = self.KH * self.LD, self.VH * self.LD
        self.CONV_CH = 2 * self.KEY + self.VAL
        self.QH, self.KVH, self.AD = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        rope = c.get("rope_parameters") or {}
        self.ROT, self.THETA = int(self.AD * rope.get("partial_rotary_factor", 1.0)), int(rope["rope_theta"])
        # QSA's indexer: its query heads and their width, a block's positions, and how many positions it chooses (▶ the
        #   attention verbs: past BUDGET / RATIO finished blocks, the best BUDGET / RATIO of them and the unfinished one's)
        self.IH, self.ID = c["indexer_n_heads"], c["indexer_head_dim"]
        self.RATIO, self.BUDGET = c["indexer_compress_ratio"], c["indexer_budget"]
        self.PICK = (self.BUDGET // self.RATIO) * self.RATIO + self.RATIO - 1
        # ⭐ THE ROWS PAST THE INDEXER'S WINDOW AT ONCE (NN-234, ▶ ai_qwen_4's `attention_rows`): its scratch holds this many
        #   chosen rows' scores, positions, keys and values — a row's keys and values PICK of each (4.2 MB here)
        self.SPARSE_ROWS = SPARSE_ROWS
        self.ATTENDED = min(self.max_context, self.PICK)          # the most positions a query attends
        self.EXPERTS, self.TOPK, self.INTER = c["num_experts"], c["num_experts_per_tok"], c["moe_intermediate_size"]
        if c.get("shared_expert_intermediate_size", self.INTER) != self.INTER:
            raise Refused("the shared expert is another width than the routed ones")
        self.EPSILON = float(c["rms_norm_eps"])
        self.kinds = {l: ("f" if c["layer_types"][l] != "linear_attention" else "d") for l in range(self.LAYERS)}
        self.PLE = [i - 1 for i in c.get("ple_layer_ids") or []]
        self.CONV_K, self.DIL = c["ple_conv_kernel_size"], c["ngram_size"]
        # `layers`: the layers this boot runs, from the first, the head after the last — a check on a part of the model
        #   (▶ test/src_qwen4_exp_qsa.py); every layer by default
        self.run_layers = list(range(self.LAYERS)) if layers is None else sorted(set(int(l) for l in layers))
        if not self.run_layers or self.run_layers[0] != 0 or self.run_layers[-1] >= self.LAYERS:
            raise Refused("layers %r: from layer 0, below %d" % (layers, self.LAYERS))
        self.PLE = [l for l in self.PLE if l in self.run_layers]
        rec = b.record(0, SITES[0] + ".input_mix_weight_up.weight")
        self.R = rec.cols
        # the rank turned as the pack turned its columns, block by block down the ladder — Flash-Next's 384 a 256 and a
        #   128, Qwen 4's 256 one block — and so the program (`rotate_rank`, RANK_BLOCKS) and ai_qwen_4's verbs turn it
        self.RANK_BLOCKS, rest = NC.blocks_for(self.R)
        if rest or not self.RANK_BLOCKS:
            raise Refused("the gated residual's rank %d is not a whole ladder of blocks the program rotates (pack it with "
                          "nn_pack_model's padded rank)" % self.R)
        g = pickle.load(open(os.path.join(folder.path, "global.pkl"), "rb"))
        self.global_ = g
        self.VOCAB = int(g["lm_head.weight"]["rows"])
        self.ng = NGram(folder.path)
        # a prompt's chunk: its rows through a layer before the next, the routed experts once over them (▶ `prefill`); a
        #   handed input's row is ai_qwen_3's — the handed input, then its picks as words (AI_QWEN_3__HAND__ROW)
        #   ⚖ 2026-10-31 *"we need to set a variable with the threshold where single token is better and then for the rest
        #   do the gemv, up to the chunk we specify"*: a prompt shorter than `rows_from` positions is read a position at a
        #   time, a longer one as rows, `chunk` at a time — up to 4,096 (ai_qwen_3's experts_rows takes 16,384), the CPU
        #   reading each expert a chunk picks once: a chunk of 64 picks ~367 of a layer's 512, one of 512 nearly all.
        #   `MEASURED` node03 2026-10-31 with the rows verbs (measurements/2026-10-31_nn141_flash_next_node03.md): rows are
        #   faster from 8 positions (6 a tie), and the server's 474-position first turn takes 17.1 s at a chunk of 64, 14.1
        #   at 128, 11.7 at 256, 11.4 at 512 — the defaults, 8 and 512
        if not isinstance(chunk, int) or isinstance(chunk, bool) or not 1 <= chunk <= 4096:
            raise Refused("chunk is a number of positions from 1 to 4,096, not %r" % (chunk,))
        if not isinstance(rows_from, int) or isinstance(rows_from, bool) or rows_from < 1:
            raise Refused("rows_from is the prompt's length from which it is read as rows, 1 or more, not %r" % (rows_from,))
        self.CHUNK = min(chunk, max_context)
        self.ROWS_FROM = rows_from
        # ⭐ THE ROUTED EXPERTS' ARITHMETIC, ONE FOR THE MACHINE (▶ `experts_file.arithmetic`, NN-272): A — x in int8 with one
        #   scale a vector, a row one int32 (src/docs/design/pending/integer_experts.md §1, §3) — or exact. The CPU computes
        #   experts in every setup, and a card beside it where it holds a tier (`card_experts_gb`): A where the two are mixed
        #   and the card's family answers A's doors, A on the CPU alone where its family prefers it, exact elsewhere;
        #   `experts_int8` true A, false exact. The experts split over the sockets by rows (`sockets` 2) take it too: every
        #   part reads the whole vector, so its rows are one worker's (ai_qwen_3's AI_QWEN_3__EXP__PART_INT8). The tables' cell (ai_qwen_3's AI_QWEN_3__EXP__INT8): 0 exact, 3 A — a card's, its tier's and a
        #   prompt's rows it computes (`prompt_on`), 3 where the machine's is A and its family answers A's doors.
        tier_gb = float(card_experts_gb or 0)
        a = experts_file.arithmetic(experts_int8, machine, cpu=True, card=tier_gb > 0) == "a"
        self.CPU_CELL = 3 if a else 0
        self.CARD_CELL = 3 if a and getattr(machine, "silicon", None) in experts_file.A_FAMILIES else 0
        # whether any side's experts compute in integers — the two forms' bound reads it (▶ test/two_forms.py)
        self.EXPERTS_INT8 = self.CPU_CELL != 0 or self.CARD_CELL != 0
        self.HANDED_INPUT_ROW = ((2 * (self.H + 16 + self.INTER) + 7) & ~7) + 8 * self.TOPK
        self.EOS2 = np.array([self.ng.eos, self.ng.eos], dtype="<i4").tobytes()      # `previous_tokens` before position 0
        # ⭐ SEATS (NN-147, ▶ seats.md): the conversations held on the card at once, each its own state, its
        #   streams and its MoE carry, the weights one — the card on one seat's dense part while the CPU computes another's
        #   experts, as their chains interleave on the card's queue. A seat's programs run in its own view (▶ `load`), the
        #   program's names bound to its buffers; seat 0's are the names themselves.
        if not isinstance(seats, int) or isinstance(seats, bool) or not 1 <= seats <= self.SEATS_MOST:
            raise Refused("seats is a count from 1 to %d, not %r" % (self.SEATS_MOST, seats))
        # ⭐ CARDS (`cards`, the boot's num_cards with multi_user "yes"): each card the whole dense model and its own seats, the CPU worker the
        #   routed experts of every card's — a card a worker, the CPU the worker after them. Card k's program is card 0's:
        #   its buffers, tables and values are bound under the program's own names and frozen in the view its sections run
        #   in (`names_s<seat>`), each card's bound over the one after's and card 0's last (▶ `load`). Seats are numbered across
        #   the cards, a card's `seats` after the one before's: card c's seat s is seat c·seats + s.
        # ⭐ ONE CONVERSATION OVER A GROUP OF CARDS (`tensor_parallel`, the boot's num_cards with multi_user "no", ⚖ 2026-11-30
        #   *"flash next should be done"*): every card the whole dense model on the same tokens, each a seat of the one
        #   conversation, its steps from a thread of its own (▶ `_in_group`); the routed experts shared out among the
        #   cards' tiers (nn's RANKS), card 0 alone asking the CPU for the picks no card holds, and each layer's routed sums
        #   the group's sum (▶ qwen4_exp.lisp, GROUPED). A second card doubles the tier's room for the conversation, not its
        #   context: every card holds the whole of it.
        if not isinstance(tensor_parallel, int) or isinstance(tensor_parallel, bool) or tensor_parallel < 1:
            raise Refused("tensor_parallel is a count of cards, 1 or more, not %r" % (tensor_parallel,))
        self.GROUPED = tensor_parallel > 1
        # a group's state is on every card, which a write back to card 0's does not reach: a conversation put away is its
        #   tokens, read again when it comes back (▶ session's PARKS, as GLM's and Inkling's groups')
        self.PARKS = not self.GROUPED
        if self.GROUPED:
            if cards is not None and len(cards) != tensor_parallel:
                raise Refused("tensor_parallel %d and cards %r say two things: one of them" % (tensor_parallel, cards))
            if seats != 1:
                raise Refused("a group of cards seats one conversation: seats 1")
            if verbs is not True:
                raise Refused("a group of cards reads its rows with ai_qwen_4's verbs: verbs true")
            cards = list(range(tensor_parallel)) if cards is None else cards
        # ⭐ THE HEADS SPLIT OVER THE GROUP (NN-233, ⚖ 2026-12-01 *"go ahead with the plan"*): each card its share of the
        #   attention's query heads and of the DeltaNet's key and value heads — those heads' rows of each projection in, the
        #   same columns of the projection out — so a card's mixer is a partial sum the group adds before the streams take
        #   it (▶ qwen4_exp.lisp, GROUPED). The indexer, the n-gram site and the streams stay whole on every card. More cards
        #   than key-value heads hold a copy each of the one their query heads read — KV_REP cards a head — as qwen3_5's
        #   group does. From here on the head counts are a card's; FULL keeps the model's.
        self.FULL = dict(KH=self.KH, VH=self.VH, QH=self.QH, KVH=self.KVH)
        self.KV_REP = 1
        if self.GROUPED:
            P = tensor_parallel
            kv_cut = self.KVH % P and P % self.KVH
            if any(n % P for n in (self.KH, self.VH, self.QH)) or kv_cut:
                raise Refused("%d cards do not split the heads evenly (%d and %d DeltaNet key and value heads, %d query "
                              "and %d key-value heads)" % (P, self.KH, self.VH, self.QH, self.KVH))
            # a card's mixer output is rotated in 512-blocks before its projection out, as the whole one's: whole blocks
            if (self.QH // P * self.AD) % 512 or (self.VH // P * self.LD) % 512:
                raise Refused("%d cards leave a card's heads outside whole 512-blocks (%d attention and %d DeltaNet "
                              "columns)" % (P, self.QH // P * self.AD, self.VH // P * self.LD))
            self.KV_REP = max(1, P // self.KVH)
            self.KH, self.VH, self.QH, self.KVH = self.KH // P, self.VH // P, self.QH // P, max(1, self.KVH // P)
            self.KEY, self.VAL = self.KH * self.LD, self.VH * self.LD
            self.CONV_CH = 2 * self.KEY + self.VAL
        cards = [0] if cards is None else list(cards)
        if not cards or len(set(cards)) != len(cards) \
                or not all(isinstance(c, int) and not isinstance(c, bool) and c >= 0 for c in cards):
            raise Refused("cards is a list of one or more cards, each once, not %r" % (cards,))
        self.CARD_IDS, self.CARDS = cards, len(cards)
        self.CPU = self.CARDS
        if self.CARDS > 1 and seats > 1:
            raise Refused("several cards hold a seat each for now: seats 1")
        # ⭐ EVERY SEAT ITS OWN CHAIN (⚖ 2026-11-04 *"simply a self-queuing exercise"*, ▶ qwen4_exp.lisp's chain): a seat's
        #   position runs as steps on its card's worker, each layer's experts handed the CPU between two, so the card runs
        #   another seat's step while the CPU computes, and the CPU serves whichever seat's experts came first. Each seat
        #   steps from a thread of its own (▶ the session's `ALONE`).
        self.CARD_SEATS = seats                    # a card's seats — the program's SEATS
        # ⛳ A PROMPT IS ITS CARD'S ALONE: a chunk's n-gram rows are the card's buffer, written by the host before the chunk
        #   runs, so a card's prompts — and its `generate`s, whose answer buffers are the card's — take its lock; a seat's
        #   steps between them need none
        self._card_locks = [threading.Lock() for _ in range(self.CARDS)]
        self.VIEWS = self.CARDS * seats            # the seats' views: a card's seats each — a group's card one of its own
        self.SEATS, self.SEAT = (1 if self.GROUPED else self.VIEWS), 0
        # where the routed experts are held: RAM or the disk (▶ experts_file.choose)
        self.EPLAN = NL.expert_plan(b, 0, self.EXPERTS)
        self.EXPERTS_FROM = experts_file.choose(experts_from, self.EXPERTS * self.LAYERS * self.EPLAN.slot_bytes)
        # ⛔ SEVERAL CONVERSATIONS AT ONCE TAKE EVERY EXPERT IN RAM (▶ experts_file's SEATED_FROM_DISK)
        if self.SEATS > 1 and self.EXPERTS_FROM == "disk":
            raise Refused(experts_file.SEATED_FROM_DISK)
        # ⭐ A PROMPT'S EXPERTS ON ITS OWN CARD (`prompt_on`, ▶ seats.md): a chunk's routed experts computed on the card
        #   of the seat reading it — the picks its tier holds from the tier, every other streamed from the CPU's memory
        #   through a ring of the card's own a batch ahead of the GEMM (nn's tier and its stream, NN-115 ②) — the CPU left
        #   to the other cards' answers. The promotion threshold is past any chunk's picks, so a prompt promotes nothing
        #   into the tier: the ring is its staging, and the tier the positions' to fill; without `card_experts_gb` the
        #   tier is a slot a layer. "card": a chunk of `card_from` positions or more read so, a shorter one by the CPU's
        #   `experts_rows`, which copies nothing to the card; "cpu": every chunk by the CPU's; "auto" (the default):
        #   "card" where the boot allows it — a seat a card, one CPU worker, the verbs, the experts in RAM or read from the
        #   disk (a chunk's experts the disk's cache misses read from the pack into the ring, NN-165) — else "cpu".
        #   `MEASURED` node03 2026-11-02, Flash-Next, a 10 GB tier
        #   (measurements/2026-11-02_prompt_card_crossover_node03.md): the card reads a chunk faster than the CPU from 64
        #   positions on the conversation's topic once an answer has warmed the tier, from ~80 on other prose and ~180 on
        #   code; with the tier cold, from ~150 on prose and ~240 on code. From 128 (CARD_FROM) the card is ahead or within
        #   6 % in all of these but a cold tier's code (1.23×); at 8-32 positions it is behind in every one, 1.1-1.7×.
        #   From the disk (⚖ 2026-11-09, the precision's finding): `MEASURED` the RTX 5060 Ti, a 2,035-position prompt —
        #   at 32 GB 86.8 · 87.4 positions/s on the card against 29.6 on the CPU (2.9×), the token 5% faster after it; at
        #   62 GB 96.5 · 97.1 against 29.9 · 30.1 (3.2×), the token the same over 128
        #   (measurements/2026-11-08_owed_rows_precision.md ③, ②c); node03's MI50 1.4×, its token 3-5% slower after
        #   (measurements/2026-11-08_disk_stream_node03.md).
        if prompt_on not in ("auto", "cpu", "card"):
            raise Refused("prompt_on is \"auto\", \"cpu\" or \"card\", not %r" % (prompt_on,))
        if not isinstance(card_from, int) or isinstance(card_from, bool) or card_from < 1:
            raise Refused("card_from is the chunk's length from which its experts are the card's, 1 or more, not %r"
                          % (card_from,))
        allowed = seats == 1 and sockets == 1 and verbs is True and self.EXPERTS_FROM in ("ram", "disk")
        self.PROMPT_CARD = prompt_on == "card" or prompt_on == "auto" and allowed
        if self.PROMPT_CARD and (seats > 1 or sockets > 1 or not verbs):
            raise Refused("a prompt's experts on the card take a seat a card, one CPU worker and the verbs")
        self.CARD_FROM = card_from
        # ⭐ A PROMPT READ LAYER-MAJOR (`stream`, NN-225, as GLM's and Qwen 3.5's, ▶ `_prompt_slices`): a slice of
        #   SLICE_CHUNKS chunks held on the card, every layer once over all of it — each chunk's front in order, then the
        #   layer's experts once over the slice's rows through the ring, then each chunk's close — so an expert crosses to
        #   the card once a slice, where read a chunk at a time it crosses once a chunk, and the experts' GEMMs take a
        #   slice's rows; the attention's scores stay a chunk's. `true` eight chunks, a number as many as its rows need.
        #   The prompt's experts the card's (`prompt_on`); not through OpenCL, where it is not measured
        if not (stream is False or stream is True or (isinstance(stream, int) and not isinstance(stream, bool) and stream >= 0)):
            raise Refused("stream is true, false or a slice's rows, not %r" % (stream,))
        if stream and not self.PROMPT_CARD:
            raise Refused("stream reads a prompt's experts on the card: prompt_on \"card\" (or \"auto\" where it allows it)")
        if stream and machine.silicon in OPENCL_FAMILIES:
            raise Refused("stream is not measured through OpenCL (%s): the prompt is read a chunk at a time there"
                          % machine.silicon)
        self.STREAM_ON = bool(stream)
        self.SLICE_CHUNKS = (8 if stream is True else max(1, -(-int(stream) // self.CHUNK))) if self.STREAM_ON else 1
        self.SLICE_ROWS = self.SLICE_CHUNKS * self.CHUNK
        # ⭐ A CARD'S TIER OF ROUTED EXPERTS FOR ONE SEAT (`card_experts_gb`, NN-48's, as Qwen 3.5's): the card computes the
        #   picks it holds and the CPU the rest, the two sums added; an expert the CPU computed earns a slot by nn's
        #   qualifier and is copied whole from the CPU's memory while the card computes, `card_landing` a visit at most.
        #   ⚖ 2026-11-01 *"go ahead with the card tier knowing it will be an optimization reserved for the single seat user"*
        #   (seats.md: one seat a card keeps the tier, more refuse it). ⛳ A routed sum split between the card and the CPU
        #   repeats from boot, not from one request to the next, as the tier fills (NN-70).
        if not isinstance(card_experts_gb, (int, float)) or isinstance(card_experts_gb, bool) or card_experts_gb < 0:
            raise Refused("card_experts_gb is the card's room for a tier of experts, in GB, not %r" % (card_experts_gb,))
        if not isinstance(card_landing, int) or isinstance(card_landing, bool) or card_landing < 1:
            raise Refused("card_landing is the most promotions a visit starts, 1 or more, not %r" % (card_landing,))
        self.CARD_GB, self.CARD_LANDING = float(card_experts_gb), card_landing
        # ⭐ THE FULL LAYERS' ROWS NO CONVERSATION HAS REACHED, LENT TO THE TIER (NN-250, as Inkling's and Qwen's — ▶ `_lend`):
        #   `lend_cache` false keeps the tier to its own slots
        self.LEND_ON = bool(lend_cache)
        #   Two cards keep a tier each, a seat a card (▶ qwen4_exp.lisp's tiered cards). ⭐ BESIDE TWO SOCKETS (`sockets` 2,
        #   NN-306): a promotion stitched whole from both sockets' parts — each socket's I/2 gate and up rows and its H/2
        #   down rows, put in their places (nn's DOWN_BY_ROWS) — and the picks the tier holds marked for both sockets,
        #   which leave them out of their halves (ai_qwen_3's `experts_up` / `experts_down`).
        if self.CARD_GB and (seats > 1 or not verbs):
            raise Refused("a card's tier of experts is its one seat's: a seat a card and the verbs")
        self._plan()
        # a card's experts come from the CPU's memory: a prompt's streamed from their places in RAM, or from the disk tier's
        #   cache, an expert it does not hold read into it first (NN-165, nn's BACKINGS); the tier's promoted from their
        #   places in RAM, or from that cache — the slot the CPU worker holds the expert in when it is made (NN-164, nn's
        #   EXCLUSIVE 2: the tier promotes a layer's most picked, the top of that cache). "auto" keeps the disk's on the CPU
        if self.PROMPT_CARD and self.EXPERTS_FROM not in ("ram", "disk"):
            raise Refused("a prompt's experts on the card come from their places in RAM or the disk's cache there: "
                          "experts_from 'ram' or 'disk', not %r" % self.EXPERTS_FROM)
        if self.CARD_GB and self.EXPERTS_FROM not in ("ram", "disk"):
            raise Refused("a card's tier of experts comes from the experts in RAM or their cache there: experts_from 'ram' or "
                          "'disk', not %r" % self.EXPERTS_FROM)
        # ⭐ THE ROUTED EXPERTS OVER THE SOCKETS (`sockets` 2): a CPU worker a NUMA node (x86_avx2's devices 1 and 2), each
        #   holding in its own node's memory its part of every expert — I/2 of its gate and up rows and H/2 of its down's
        #   rows (▶ nn_load_bundle.expert_part_plan). A layer's experts are then two steps on both sockets at once,
        #   ai_qwen_3's `experts_up` and `experts_down`, each socket's activations copied to the other between them, and
        #   the two halves of the routed sum added on the card (▶ qwen4_exp.lisp `close`). Split by rows, not by inner
        #   width: the down's 640 columns are rotated as 512 and 128, which no even cut of the width keeps whole.
        #   ⛳ The parts are read whole into RAM — the verbs take resident experts only — and a prompt's rows have no
        #   parted form yet, so with two sockets a prompt is read a position at a time.
        if sockets not in (1, 2):
            raise Refused("sockets is 1 or 2, not %r" % (sockets,))
        if sockets == 2:
            if self.EXPERTS_FROM != "ram":
                raise Refused("the experts split over the sockets are held in their memory whole — experts_from 'ram', "
                              "not %r" % self.EXPERTS_FROM)
            if machine is not None and machine.e.devices(machine.cpu) < 3:
                raise Refused("sockets 2 needs two NUMA nodes, a CPU worker each — this machine's x86 family has %d device(s)"
                              % machine.e.devices(machine.cpu))
            self.PPLAN = NL.expert_part_plan(b, 0, self.EXPERTS, sockets)
        self.SOCKETS = sockets
        if (self.CARD_SEATS > 1 or self.CARDS > 1) and sockets > 1:
            raise Refused("seats and cards take the experts on one CPU worker: sockets 1")
        # ⭐ THE CPU'S EXPERTS A SOCKET EACH (`experts_sockets` 2, NN-250 — ▶ `experts_file.sockets`, qwen3_5.py's): worker
        #   CPU + s on socket s's cores and memory holds its share of every layer's experts whole (▶ `experts_file.shares`),
        #   where `sockets` 2 splits each expert. ai_qwen_3's experts verb takes the experts its table counts from the
        #   first, so each socket's closure form hands it a position's picks in its share's own numbers (▶ qwen4_exp_cpu.lisp
        #   `socket_routed_sum`); a chunk's handed-input rows carry the model's numbers, which a share's table cannot read, so every chunk's
        #   experts are the card's (`prompt_on`, from a chunk's first row).
        self.EXPERT_SOCKETS = experts_file.sockets(
            experts_sockets, machine, self.EXPERTS * self.LAYERS * self.EPLAN.slot_bytes,
            self.EXPERTS_FROM == "ram" and sockets == 1 and self.CARDS == 1 and seats == 1 and not self.GROUPED
            and verbs is True and self.PROMPT_CARD and self.EXPERTS % 2 == 0,
            "a socket's share is handed a position's picks in its own numbers, and a chunk's handed-input rows cannot be — the "
            "prompt's experts on the card (prompt_on), the experts from RAM, one card of one seat, sockets 1, the verbs")
        self.SHARES = experts_file.shares(self.EXPERTS, self.EXPERT_SOCKETS)
        if self.EXPERT_SOCKETS > 1:
            self.CARD_FROM = 1
        # ⭐ A's PRODUCTS APART (src/docs/design/pending/integer_experts.md §2, NN-279 — as inkling2.py's EXPERTS_APART): where
        #   A's routed experts are summed over two workers — a card's tier beside the CPU, the CPU's experts a socket each,
        #   or both — each keeps its picks' products apart, a float a pick (the position tables' cell 4, ai_qwen_3's
        #   AI_QWEN_3__EXP__INT8), and the card adds them all once in ascending expert index (▶ qwen4_exp.lisp's `close` and
        #   chain, ai_qwen_3's `experts_sum`): a position's sum the CPU alone's bits, whichever worker computed each pick.
        #   One card of one seat. A prompt's rows are one worker's already — the CPU's, or the card's through its ring — and
        #   keep cell 3. ⛳ A group's cards add their routed sums as halves (the group's reduce), and so does exact: its
        #   products have no door that keeps them apart, and its sums follow each family's lanes.
        #   Beside two sockets (`sockets` 2) a card's tier keeps them apart too (NN-306): each socket's values of its rows
        #   of every pick it computes, the first socket's the weights too (ai_qwen_3's AI_QWEN_3__EXP__PART_INT8 4), the two
        #   sockets' added — each float one socket's, the other's 0 — then every pick's once with the card's.
        split = self.CARD_GB > 0 or self.EXPERT_SOCKETS > 1
        self.EXPERTS_APART = (split and self.CARDS == 1 and not self.GROUPED and self.CARD_SEATS == 1
                              and (self.SOCKETS == 1 or self.CARD_GB > 0) and self.CPU_CELL == 3 and self.CARD_CELL == 3)
        # a position's products, a float a pick: what a CPU worker answers, and the card's copies of them and its own — each
        #   pick's value before its weight a slot of H floats, then the TOPK weights (NN-290)
        self.PRODUCTS_FLOATS = self.TOPK * (self.H + 1)
        self.PRODUCTS_BYTES = 4 * self.PRODUCTS_FLOATS
        self.ROUTED_BYTES = self.PRODUCTS_BYTES if self.EXPERTS_APART else 2 * self.H
        if self.EXPERTS_APART:
            self.BUFS.update(cpu_products=self.PRODUCTS_BYTES)
            if self.CARD_GB:
                self.BUFS.update(card_products=self.PRODUCTS_BYTES)
            if self.EXPERT_SOCKETS > 1 or self.SOCKETS > 1:
                self.BUFS.update(second_socket_products=self.PRODUCTS_BYTES)
        # ⭐ THE SITES AS ai_qwen_4's VERBS (`verbs`, the default): the gated residual's before-step, the attention, the
        #   DeltaNet and the shared expert each one apply, launching the doors their nn words launch in the same order —
        #   the same bits, without the evaluator's work between them. False: the program's nn words, the reference.
        if not isinstance(verbs, bool):
            raise Refused("verbs is true or false, not %r" % (verbs,))
        self.VERBS = verbs
        self.experts_dir = experts_dir or os.path.join(folder.path, "experts")
        if ngram_from not in ram_table.WHERE:
            raise Refused("ngram_from is %s, not %r" % (", ".join("'%s'" % w for w in ram_table.WHERE), ngram_from))
        self.SLOTS = None
        if self.EXPERTS_FROM == "disk":
            # a table the config puts in RAM is held beside the cache, which its default size leaves room for
            self.SLOTS = min(self.EXPERTS * self.LAYERS,
                             experts_file.cache_bytes(self.EXPERTS * self.LAYERS * self.EPLAN.slot_bytes, experts_ram_gb,
                                                      self.ng.bytes if ngram_from == "ram" else 0)
                             // self.EPLAN.slot_bytes)
            if self.SLOTS < 4 * self.TOPK:
                raise NoRoom("%d experts is too few for a cache of them" % self.SLOTS)
        # the CPU's experts' memory — every expert in RAM, or the cache of them — as the boot's setup reads it before a load
        #   (▶ autotune's `_setup`: where the experts live, from what this process may hold); the load sets it again by its
        #   sockets' plan
        self.cpu_arena = (self.SLOTS if self.SLOTS is not None else self.EXPERTS * self.LAYERS) * self.EPLAN.slot_bytes
        # ⭐ THE N-GRAM TABLE IN RAM (`ngram_from`, NN-185): "ram" copies the pack's `ngram/` into RAM at the load, and every
        #   row a position or a prompt reads is read from there — the disk read for none (▶ `ngram_qwen4.NGram.hold`);
        #   "cache" reads the file through into the system's cache at the load and every row from the file after, as
        #   "disk" does; "disk" reads each from the file as it is asked for, through the system's cache. "auto": RAM where
        #   the table fits beside the experts' memory chosen above, the process's own and the system's share — on Windows,
        #   the cache where it fits beside them (▶ `ram_table.place`); the experts come first. The rows are the file's
        #   bytes every way, and the tokens the same.
        self.NGRAM_BESIDE = self.cpu_arena + (self.arena if ram_table.card_in_ram(machine) else 0)
        self.NGRAM_FROM = ram_table.place(ngram_from, "ngram_from", self.ng.bytes, self.NGRAM_BESIDE, self.HOST_OWN)
        self.TABLE = ("ngram_from", self.NGRAM_FROM, self.ng.bytes, self.NGRAM_BESIDE,     # what a setup says (▶ autotune)
                      "the n-gram table")
        # ⭐ THE NEXT LAYER'S EXPERTS READ AHEAD (NN-138), as qwen3_5.py's: from the disk, each layer's router also runs the
        #   next layer's on its input — its `GUESS` likeliest picks, the likeliest first — and the CPU worker reads the first
        #   of them it does not hold while the layer computes. `experts_ahead`: "auto" as many as the disk starts in that
        #   wait (nn's measure), a number that many, "no" none.
        self.GUESS = 12
        if experts_ahead in ("auto", None):
            self.AHEAD = 0
        elif str(experts_ahead).lower() in ("no", "false", "0"):
            self.AHEAD = None
        elif isinstance(experts_ahead, int) and not isinstance(experts_ahead, bool) and 0 < experts_ahead <= self.GUESS:
            self.AHEAD = experts_ahead
        else:
            raise Refused("experts_ahead is \"auto\", \"no\" or a count of experts from 1 to %d, not %r"
                          % (self.GUESS, experts_ahead))
        if self.SLOTS is None:
            self.AHEAD = None

    # ── what goes where ─────────────────────────────────────────────────────────────────────────────────────────────
    def names_of(self, l):
        n = [s + "." + g for s in SITES for g in GATED] + list(MOE)
        n += list(ATTENTION) if self.kinds[l] == "f" else list(DELTANET)
        return n + (list(NGRAM) if l in self.PLE else [])

    # ── a group's heads: how card `s` cuts a matrix (▶ __init__'s THE HEADS SPLIT, qwen3_5's `_cut`) ───────────────────
    def _cut(self, n, s):
        """Card `s`'s part of the matrix `n`: None for whole (one card, a norm, the indexer, the gates, the n-gram site,
        the MoE), ("rows", runs) or ("cols", (first, end)). Every cut is whole rows, or whole 512-blocks of a row — the
        blocks its input is rotated in — so no part pads. The DeltaNet's projection in and its convolution are its query,
        key and value channels one after another: a card's three runs of them."""
        if not self.GROUPED or n not in DELTANET + ATTENTION[:4] or n == DELTANET[7]:
            return None
        F, LD, AD = self.FULL, self.LD, self.AD
        kp, vp, qp, kvp = self.KH, self.VH, self.QH, self.KVH
        chans = [(s * kp * LD, kp * LD), (F["KH"] * LD + s * kp * LD, kp * LD), (2 * F["KH"] * LD + s * vp * LD, vp * LD)]
        kv = s // self.KV_REP * kvp * AD
        return {DELTANET[0]: ("rows", chans),                                  # in_proj_qkv
                DELTANET[1]: ("rows", [(s * vp * LD, vp * LD)]),               # in_proj_z
                DELTANET[2]: ("rows", [(s * vp, vp)]),                         # in_proj_a
                DELTANET[3]: ("rows", [(s * vp, vp)]),                         # in_proj_b
                DELTANET[4]: ("rows", chans),                                  # conv1d
                DELTANET[5]: ("cols", (s * vp, (s + 1) * vp)),                 # A_log
                DELTANET[6]: ("cols", (s * vp, (s + 1) * vp)),                 # dt_bias
                DELTANET[8]: ("cols", (s * vp * LD, (s + 1) * vp * LD)),       # out_proj
                ATTENTION[0]: ("rows", [(s * qp * 2 * AD, qp * 2 * AD)]),      # q_proj: a head's query and gate rows
                ATTENTION[1]: ("rows", [(kv, kvp * AD)]),                      # k_proj
                ATTENTION[2]: ("rows", [(kv, kvp * AD)]),                      # v_proj
                ATTENTION[3]: ("cols", (s * qp * AD, (s + 1) * qp * AD))}[n]   # o_proj

    def _part(self, l, n, s):
        """Card `s`'s bytes of layer `l`'s matrix `n` (data, scales), or None when it holds it whole."""
        c = self._cut(n, s)
        return None if c is None else NL.dense_part(self.b, n, l, **{c[0]: c[1]})

    def _plan(self):
        b = self.b
        self.ALL = sorted({n for l in self.run_layers for n in self.names_of(l)})
        self.TYPE = {n: i for i, n in enumerate(self.ALL)}
        first = {n: next(l for l in self.run_layers if n in self.names_of(l)) for n in self.ALL}
        self.PLAN = {}
        for n in self.ALL:                        # a cut matrix's slot as card 0's part — every card's part its size
            got = self._part(first[n], n, 0)
            self.PLAN[n] = NL.dense_plan(b, n, first[n]) if got is None else NL.SlotPlan(len(got[0]), 0, 0, len(got[1]))
        self.COUNT = {n: sum(1 for l in self.run_layers if n in self.names_of(l)) for n in self.ALL}
        for n in self.ALL:                        # a matrix's width one for every layer: the program reads one `project`
            ds = {b.record(l, n).d for l in self.run_layers if n in self.names_of(l)}
            if len(ds) != 1:
                raise Refused("%s is packed at widths %s across the layers" % (n, sorted(ds)))

        def plan_of(rec, gain=0.0):
            data = np.asarray(rec["vbr_data"]).tobytes()
            lut = np.asarray(rec["vbr_lut"]).astype("<f2").tobytes()
            rec.pop("vbr_data", None), rec.pop("vbr_lut", None)     # one copy held, not two (▶ the embedding's below)
            if gain:                                  # 1 + w where the code is the weight (d = 16), as the loader does
                if rec["d"] != 16:
                    raise Refused("a norm packed at d=%d" % rec["d"])
                data = (np.frombuffer(data, dtype="<f2").astype(np.float32) + gain).astype("<f2").tobytes()
            return data, lut, NL.SlotPlan(len(data), 0, 0, len(lut))
        mixer = "model.language_model.hyper_connection_mixer."
        self.GLOBAL = {"head": plan_of(self.global_["lm_head.weight"])}
        for n in GATED[:3]:
            self.GLOBAL[mixer + n] = plan_of(self.global_[mixer + n], 1.0 if n == "hc_norm.weight" else 0.0)
        self.T_GLOBAL = {k: len(self.ALL) + i for i, k in enumerate(self.GLOBAL)}
        # the card's tier — `card_experts_gb` of slots, or a slot a layer where it is only a prompt's staging — and, for a
        #   prompt's experts on the card, the ring a chunk streams through (two of the largest batches)
        self.TIER_ON = self.PROMPT_CARD or self.CARD_GB > 0
        self.T_CEXP = len(self.ALL) + len(self.GLOBAL) if self.TIER_ON else None
        self.T_STREAM = self.T_CEXP + 1 if self.PROMPT_CARD else None
        self.TIER_SLOTS = max(len(self.run_layers), int(self.CARD_GB * (1 << 30)) // self.EPLAN.slot_bytes)
        self.RING_SLOTS = 2 * expert_tier.STREAM_BATCH_MAX if self.PROMPT_CARD else 0
        self.HEAD_BITS = int(self.global_["lm_head.weight"]["d"])
        self.MIXER_BITS = {n: int(self.global_[mixer + n]["d"]) for n in GATED[1:3]}
        emb = self.global_["model.language_model.embed_tokens.weight"]
        self.emb_data = np.asarray(emb["vbr_data"]).tobytes()
        self.emb_lut = np.asarray(emb["vbr_lut"]).astype("<f2").tobytes()
        # ⭐ ONE COPY OF THE HEAD AND THE EMBEDDING (the Precision, 12-02): the records' arrays dropped once copied, so the plan holds
        #   0.6 + 0.6 GB less until the load — what the experts' cache is sized beside (`experts_file.cache_bytes`, the
        #   process's own memory at the plan). `MEASURED` the Precision, Flash-Next planned unbooted: 3.0 GB, 1.2 of them
        #   these duplicates (tracemalloc)
        emb.pop("vbr_data", None), emb.pop("vbr_lut", None)
        self.EMB_ROW_BYTES, self.EMB_BITS, self.EMB_DATA_BYTES = int(emb["row_bytes"]), int(emb["d"]), len(self.emb_data)
        self.TABLE_BYTES = (len(self.emb_data) + len(self.emb_lut) + 255) // 256 * 256
        self.arena = (sum(self.PLAN[n].slot_bytes * self.COUNT[n] for n in self.ALL)
                      + sum(p.slot_bytes for _, _, p in self.GLOBAL.values()))
        H, S, I = self.H, self.S, self.INTER
        # the card's buffers, their bytes (▶ `_buffers`): the pools are made to hold exactly these
        self.BUFS = dict(
            signs=1024, ones512=1024, signs_across_hidden=H * 2, zero_streams=S * 2, ones=S * 2, rv=64, res=64, angles=self.ROT * 4,
            streams=S * 4, injection_mix=4 * 24, mix_add=4 * 3, mix_difference=4 * 8, gate_streams=2 * S * 4, gated_values=2 * S * 4, ngram_row=H * 2, ngram_row_rotated=H * 2,
            ngram_key_value=(S + H) * 2, convolution=S * 2, convolution_tap=S * 2, convolution_activated=S * 2,
            embedding_row=H * 2, embedding_hadamard=H * 2, embedded=H * 2, normed_streams=S * 2, normed_streams_rotated=S * 2, rank_down=self.R * 2, rank_scaled=self.R * 2, rank_activated=self.R * 2, rank_activated_rotated=self.R * 2,
            stream_gates=S * 2, stream_gates_sigmoid=S * 2, gated_streams=S * 2, sum_of_two_streams=H * 2, sum_of_three_streams=H * 2, sum_of_four_streams=H * 2, mixer_input=H * 2, mixer_input_rotated=H * 2, expert_input=H * 2, expert_input_rotated=H * 2,
            injection_logits=16, injection_scaled=16, injection_sigmoid=16, injection=16, expert_injection=16,
            deltanet_qkv=self.CONV_CH * 2, deltanet_output_gate=self.VAL * 2, deltanet_a=self.VH * 2, deltanet_b=self.VH * 2, deltanet_beta=self.VH * 2, decay_sum=self.VH * 2,
            decay_softplus=self.VH * 2, decay_exp=self.VH * 2, decay_product=self.VH * 2, decay=self.VH * 2,
            deltanet_convolved=self.CONV_CH * 2,
            deltanet_core=self.VAL * 2, deltanet_core_rotated=self.VAL * 2, mixer_output=H * 2, layer_output=H * 2,
            queries_and_gates=self.QH * 2 * self.AD * 2, queries=self.QH * self.AD * 2, query_gates=self.QH * self.AD * 2, new_keys=self.KVH * self.AD * 2,
            new_values=self.KVH * self.AD * 2, attention_scores=self.QH * self.ATTENDED * 4, attention_output=self.QH * self.AD * 2,
            attention_gated=self.QH * self.AD * 2, attention_gated_rotated=self.QH * self.AD * 2,
            router_logits=self.EXPERTS * 2, router_weights=64, next_router_logits=self.EXPERTS * 2, guess_weights=64, handed_input=2 * (H + 16 + I), routed=H * 2, routed_second=H * 2, shared_gate=I * 2, shared_up=I * 2, shared_activation=I * 2,
            shared_activation_rotated=I * 2, shared_down=H * 2, shared_gate_logit=16, shared_gate_sigmoid=16, shared_output=H * 2, head_input=H * 2, head_input_rotated=H * 2, logits_h=self.VOCAB * 2)
        C = self.CHUNK                             # a prompt's chunk: a row of each a position (▶ the program's `prompt_rows`)
        # with `stream` a slice's rows (▶ the program's `rows_slice`): the ones it keeps from a chunk's router to its
        #   close, its streams and its n-gram rows; a chunk's angles each its own
        SR = self.SLICE_ROWS
        self.BUFS.update(streams_rows=SR * S * 4, ngram_rows=SR * H * 2, angles_rows=C * self.ROT * 4, router_logits_rows=C * self.EXPERTS * 2,
                         handed_inputs=SR * self.HANDED_INPUT_ROW, expert_input_rows=SR * H * 2, expert_input_rotated_rows=SR * H * 2, expert_injection_rows=SR * 16, shared_output_rows=SR * H * 2,
                         routed_rows=SR * H * 2)
        for c in range(1, self.SLICE_CHUNKS):
            self.BUFS["angles_rows%d" % c] = C * self.ROT * 4
        # ai_qwen_4's scratch: the largest any verb carves of it, every piece on a 256-byte boundary (▶ its layer__abi)
        carve = lambda *halves: sum((2 * n + 255) // 256 * 256 for n in halves)
        QW, KVW, VH, VAL, M, R = self.QH * self.AD, self.KVH * self.AD, self.VH, self.VAL, self.HC, self.R
        IW, IQ, PICK, BLOCKS = self.IH * self.ID + self.ID, self.IH * self.ID, self.PICK, self.max_context // self.RATIO
        SP = min(self.SPARSE_ROWS, C)
        self.BUFS["layer_scratch"] = max(carve(S, S, R, R, R, S, M),
                               carve(H, 2 * QW, KVW, KVW, QW, QW, QW, QW, QW, 2 * QW,
                                     IW, IQ, self.ID, self.RATIO * self.ID, 2 * self.ROT, 2 * BLOCKS, 2 * PICK, 2,
                                     PICK * KVW, PICK * KVW),
                               carve(H, self.CONV_CH, VAL, VH, VH, VH, VH, self.CONV_CH, VAL, VAL),
                               carve(I, I, I, I, H, 1, 1))
        # …and a chunk's, its rows at once (the rows verbs, ▶ ai_qwen_4's layer__abi): their scratch, the chunk's attention
        #   scores over the context, a mix a row (no pre, the injection's post, the identity as comb), the sites' rows
        self.BUFS["rows_scratch"] = max(carve(4 * C, C * S, C * S, C * R, C * R, C * R, C * R, C * S, C * S, C * S, M * C * H, C * H,
                                     C * H, C * M, C * M, C * M),
                               carve(4 * C, C * H, C * self.CONV_CH, C * VAL, C * VH, C * VH, C * VH, C * VH, C * self.CONV_CH,
                                     C * VAL, C * VAL),
                               carve(4 * C, 4 * C, C * H, C * 2 * QW, C * KVW, C * QW, C * QW, C * QW, C * QW,
                                     C * IW, C * IQ, C * IQ, (C // self.RATIO + 1) * self.RATIO * self.ID,
                                     (C // self.RATIO + 1) * self.ID, (C // self.RATIO + 1) * 2 * self.ROT, SP * 2 * BLOCKS,
                                     SP * 2 * PICK, 2 * SP, SP * PICK * KVW, SP * PICK * KVW),
                               carve(4 * C, C * I, C * I, C * I, C * I, C * H, C, C))
        self.MIX_ROW = 2 * M + M * M
        self.BUFS.update(attention_scores_rows=C * self.QH * self.ATTENDED * 4, injection_mix_rows=C * self.MIX_ROW * 4, mixer_input_rows=C * H * 2, mixer_output_rows=C * H * 2,
                         injection_rows=C * 16)
        if self.PROMPT_CARD:                       # the card's `experts_rows` over a chunk — or a slice: its scratch, as the CPU's
            P = SR * self.TOPK
            self.BUFS.update(card_experts_rows_scratch=2 * SR * H + 16 * P + 2 * P + 8 * P * I + 4 * SR * self.TOPK * H + 4096)
        if self.TIER_ON:
            self.BUFS.update(zero_hidden=H * 2)
        if self.CARD_GB:                           # a position's: the card's experts' scratch, as Qwen 3.5's, its routed sum
            self.BUFS.update(card_experts_scratch=2 * (self.TOPK * 2 * I + 2 * self.TOPK * I), routed_card=H * 2)
        # ⭐ THE SLICE ONE SLOT OF ITS OWN (▶ deepseek4.py's, inkling2.py's): a slice's rows — their streams, n-gram rows,
        #   handed_inputs, what a chunk keeps from its router to its close, the routed and shared rows — and the experts' scratch
        #   over all its picks, parts of one slot of an expert type of its own, outside the pools. As pool buffers they
        #   took the five classes' boundaries from the context's own buffers, which then rounded up: at 164,864 positions
        #   the pool 10.0 GB without a slice, 10.9 GB with 2,048 rows, 12.1 GB with 4,096; at 82,944 the 4,096 rows'
        #   scratch in the n-gram state's 1.6 GB class with its two spares (`MEASURED` the Precision 2026-11-29, the plan
        #   unbooted: measurements/2026-11-29_flash_next_slice_slot_precision.md ②). One card: a group's keep them as buffers.
        self.T_SLICE = self.SLICE = self.SLICE_PLAN = self.SLICE_AT = None
        if self.STREAM_ON and self.SLICE_CHUNKS > 1 and self.CARDS == 1:
            self.T_SLICE, self.SLICE, at = self.T_STREAM + 1, {}, 0
            for name in SLICE_PARTS:
                size = self.BUFS.pop(name)
                self.SLICE[name] = (at, size)
                at = (at + size + 4095) // 4096 * 4096
            self.SLICE_PLAN = NL.SlotPlan(at, 0, 0, 256)
        self.S_BYTES, self.W_BYTES = self.VH * self.LD * self.LD * 4, self.CONV_CH * 3 * 2
        self.KV_BYTES = self.max_context * self.KVH * self.AD * 2
        self.GVN_BYTES = self.max_context * S * 2
        self.STATE = {}
        for l in self.run_layers:
            if self.kinds[l] == "d":
                self.STATE["s32_%d" % l], self.STATE["cwin%d" % l] = self.S_BYTES, self.W_BYTES
            else:
                self.STATE["kc%d" % l], self.STATE["vc%d" % l] = self.KV_BYTES, self.KV_BYTES
                self.STATE["ik%d" % l] = self.max_context * self.ID * 2                    # the indexer's keys, a position's
                self.STATE["ip%d" % l] = (self.max_context // self.RATIO) * self.ID * 2    # …and a block's
        self.STATE["previous_tokens"] = 8                    # the two tokens before the next position: the n-gram hash reads them
        for l in self.PLE:
            self.STATE["gvn%d" % l] = self.GVN_BYTES
            self.STATE["weng%d" % l] = S * 2
            for k in range(self.CONV_K):
                self.STATE["wtap%d_%d" % (l, k)] = S * 2
        # a seat's own past the first: its conversation's state and what its step carries between its sites
        own = [(name, n) for name, n in self.STATE.items() if not name.startswith(("weng", "wtap"))]
        for seat in range(1, self.CARD_SEATS):
            for name in self.SEAT_BUFS:
                self.BUFS[self.seat_name(name, seat)] = self.BUFS[name]
            for name, n in own:
                self.STATE[self.seat_name(name, seat)] = n
        # ⭐ WITH A TIER, THE FULL LAYERS' KEYS AND VALUES IN THE CARD'S ARENA (NN-250, as Inkling's NN-93): a collection of
        #   their own, a slot a full layer — its keys in the slot's up half, its values in its down — so the rows past a
        #   conversation's length, which nothing reads (a position writes row `pos` and reads `pos + 1` rows; a prompt's
        #   chunk its own and those before), are memory nn's `nn__element_cache__borrow` may give the tier: `most` slots a region
        #   at the most, two regions a full layer. One card, one seat: the tier's own case (▶ `card_experts_gb`)
        self.TIER_LEAST = len(self.run_layers) * self.EPLAN.slot_bytes      # the least tier it takes: a slot a layer
        self.T_KV, self.KVPLAN, self.KV_LAYERS, self.KV_AT, self.LEND = None, None, [], {}, None
        full = [l for l in self.run_layers if self.kinds[l] == "f"]
        if self.CARD_GB and self.LEND_ON and self.CARDS == 1 and self.CARD_SEATS == 1 and full:
            self.T_KV = max(t for t in (self.T_CEXP, self.T_STREAM, self.T_SLICE) if t is not None) + 1
            self.KVPLAN, self.KV_LAYERS = NL.SlotPlan(self.KV_BYTES, 0, 0, self.KV_BYTES), full
            for l in full:
                del self.STATE["kc%d" % l], self.STATE["vc%d" % l]
            most = self.KV_BYTES // self.EPLAN.slot_bytes
            if most:
                self.LEND = dict(row=self.KVH * self.AD * 2, regions=2 * len(full), most=most)

    POOLS = ("partials", "resid", "attn_out", "main", "logits")

    @staticmethod
    def _room(n):
        """An ask's room in a class: on a 256-byte boundary, 64 bytes at least."""
        return max(64, (n + 255) // 256 * 256)

    @classmethod
    def _classes(cls, asks, spare, reach):
        """Five buffer classes' sizes for `asks` (bytes): the five of the asks' own sizes that hold them, and `spare` more
        of each class up to the one `reach` (the largest working buffer) falls in, in the fewest bytes — a class above it
        holds the conversation's state alone, made once, and keeps no spare (▶ `_pools`). ⚖ 2026-11-09 *"let's fix the
        card pool"*: cut at the asks' median, upper quartile, ninetieth percentile and two largest, Flash-Next's 47.8 KB
        of state a position took 119 KB of the card — the n-gram layer's values the largest class and its two spares, the
        indexer's keys rounded into K's class — and past ~200k positions an empty class twice the largest
        (measurements/2026-11-09_auto_context_node03.md ③)."""
        rooms = sorted(set(cls._room(n) for n in asks))
        count = {r: 0 for r in rooms}
        for n in asks:
            count[cls._room(n)] += 1
        top = next((r for r in rooms if r >= cls._room(reach)), rooms[-1])
        m = len(rooms)

        def cost(i, j):                 # a class of rooms[j] holding the asks of rooms (i, j], and its spares
            return rooms[j] * (sum(count[rooms[t]] for t in range(i + 1, j + 1)) + (spare if rooms[j] <= top else 0))
        best = {(1, j): (cost(-1, j), None) for j in range(m)}
        for k in range(2, min(5, m) + 1):
            for j in range(k - 1, m):
                best[(k, j)] = min((best[(k - 1, i)][0] + cost(i, j), i) for i in range(k - 2, j))
        k = min(range(1, min(5, m) + 1), key=lambda k: best[(k, m - 1)][0])   # fewer classes where a spare costs more
        j, sizes = m - 1, []
        while j is not None:
            sizes.append(rooms[j])
            j = best[(k, j)][1]
            k -= 1
        sizes = sorted(sizes)
        while len(sizes) < 5:           # fewer sizes than classes: the rest past the largest, holding nothing
            sizes.append(sizes[-1] * 2)
        return sizes

    @classmethod
    def _pools(cls, sizes, asks, spare, reach):
        """The classes `sizes` holding `asks`, each in the smallest class that fits (▶ nn's `zzprivate_take`), and
        `spare` more of each class up to the one `reach` falls in — none above it, where only the state is."""
        qty = dict.fromkeys(cls.POOLS, 0)
        for n in asks:
            qty[cls.POOLS[next(i for i, s in enumerate(sizes) if s >= n)]] += 1
        top = next(s for s in sizes if s >= cls._room(reach))
        return "".join("nn__buffer_%s__size_bytes:%d\nnn__buffer_%s__qty:%d\n" % (nm, s, nm, qty[nm] + (spare if s <= top else 0))
                       for nm, s in zip(cls.POOLS, sizes))

    def device_params(self):
        """The boot's sections: each card's (its pools, its arena, its collections — every card's the same) and the CPU
        worker's (the experts)."""
        types = "".join("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:%d\n"
                        % (self.TYPE[n], self.PLAN[n].up_bytes, self.TYPE[n], self.PLAN[n].down_bytes, self.TYPE[n],
                           self.COUNT[n]) for n in self.ALL)
        for k, t in self.T_GLOBAL.items():
            p = self.GLOBAL[k][2]
            types += ("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:1\n"
                      % (t, p.up_bytes, t, p.down_bytes, t))
        tier_bytes, n_types = 0, len(self.ALL) + len(self.T_GLOBAL)
        if self.TIER_ON:                           # the tier's slots and the ring's, laid out as the CPU's
            e = self.EPLAN
            for t, n in ((self.T_CEXP, self.TIER_SLOTS), (self.T_STREAM, self.RING_SLOTS)):
                if t is None:
                    continue
                types += ("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:%d\n"
                          % (t, e.up_bytes, t, e.down_bytes, t, n))
                n_types += 1
            tier_bytes = (self.TIER_SLOTS + self.RING_SLOTS) * e.slot_bytes
            if self.LEND:                          # the links for the slots the tier may be lent (▶ nn's `__lendable`)
                types += "nn__expert__type%d__lendable:%d\n" % (self.T_CEXP, self.LEND["regions"] * self.LEND["most"])
        if self.T_SLICE is not None:               # the slice's one slot (▶ `_plan`)
            p = self.SLICE_PLAN
            types += ("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:1\n"
                      % (self.T_SLICE, p.up_bytes, self.T_SLICE, p.down_bytes, self.T_SLICE))
            n_types += 1
            tier_bytes += p.slot_bytes
        if self.T_KV is not None:                  # the full layers' keys and values, a slot a full layer (▶ `_plan`)
            p = self.KVPLAN
            types += ("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:%d\n"
                      % (self.T_KV, p.up_bytes, self.T_KV, p.down_bytes, self.T_KV, len(self.KV_LAYERS)))
            n_types += 1
            tier_bytes += len(self.KV_LAYERS) * p.slot_bytes
        n_d = sum(1 for k in self.kinds.values() if k == "d")
        common = ("nn__cartridge_sink__tokens:1\nnn__cartridge_sink__bytes_per_token_layer:64\n"
                  "nn__cartridge_tq4__tokens:1\nnn__cartridge_tq4__bytes_per_token_layer:64\n"
                  "nn__cartridge_tq6__tokens:1\nnn__cartridge_tq6__bytes_per_token_layer:64\n"
                  "nn__cartridge_fp32__tokens:1\nnn__cartridge_fp32__bytes_per_token_layer:64\n"
                  "nn__model__kv_cache_layers_fullattn:%d\nnn__model__kv_cache_layers_deltanet:%d\n"
                  "nn__conversation__text_size_kb:4\nnn__deltanet_state__bytes_per_layer:64\n"
                  "nn__model__layer_types:%s\n" % (self.LAYERS - n_d, n_d, "".join(self.kinds[l] for l in range(self.LAYERS))))
        # ⛔ THE CARD'S AND THE CPU'S CLASSES ARE THE SAME SIZES, NAME FOR NAME: a copy between the two reads the source
        #   buffer's room from its class in the copying worker's own table (▶ nn's `room_of_any`), so a class sized
        #   otherwise on the other side misreports a crossing buffer's room. `MEASURED` node03 2026-10-31: with the CPU's
        #   classes Qwen 3.5's, a 256-row chunk's handed inputs and routed rows refused every copy over 1 MiB — the card's
        #   "resid" 1 MiB read against the CPU's 2 MB (measurements/2026-10-31_nn141_flash_next_node03.md). The CPU's
        #   largest class alone is raised, to its rows' scratch; nothing of that class crosses.
        card_asks = list(self.BUFS.values()) + list(self.STATE.values())
        self.CLASSES = self._classes(card_asks, 2, max(self.BUFS.values()))
        card = (self._pools(self.CLASSES, card_asks, 2, max(self.BUFS.values()))
                + "nn__expert_cache_l1__size_mb:%d\n" % ((self.arena + tier_bytes + (256 << 20)) >> 20) + common
                + "nn__expert__types:%d\n%s" % (n_types, types)
                + "nn__ram_buffer_result__size_bytes:64\nnn__ram_buffer_result__qty:1\n"
                  "nn__ram_buffer_experts__size_bytes:64\nnn__ram_buffer_experts__qty:1\n"
                  "nn__ram_buffer_table__size_bytes:%d\nnn__ram_buffer_table__qty:1\n" % self.TABLE_BYTES)
        p = self.EPLAN if self.SOCKETS == 1 else self.PPLAN
        slots = self.SLOTS if self.SLOTS is not None else self.SHARES[0][1] * self.LAYERS    # a socket's share, equal
        self.cpu_arena = slots * p.slot_bytes
        # a prompt's on the CPU: its handed-input rows, its routed rows and `experts_rows`' scratch (▶ ai_qwen_3's `experts_rows`,
        #   sized as qwen3_5.py sizes it), in the largest of the pools
        P, H, I = self.CHUNK * self.TOPK, self.H, self.INTER
        self.RSCRATCH = 2 * self.CHUNK * H + 16 * P + 2 * P + 8 * P * I + 4 * self.CHUNK * self.TOPK * H + 64
        if self.SOCKETS == 1:
            cpu_asks = [1024, H * 2, 2 * (H + 16), self.ROUTED_BYTES, 131072, self.CHUNK * self.HANDED_INPUT_ROW,
                        self.CHUNK * H * 2, self.RSCRATCH]
        else:                                      # a socket's: the handed input, its activations and the other's, its half sum
            cpu_asks = [1024, H * 2, 2 * (H + 16 + I), self.ACT_BYTES, self.ACT_BYTES, self.ROUTED_BYTES, 131072]
        cpu_asks += [2 * (H + 16), H * 2] * (self.CARD_SEATS - 1)     # a seat's own handed input and routed sum past the first
        cpu_asks += [2 * (H + 16), H * 2, self.CHUNK * self.HANDED_INPUT_ROW, self.CHUNK * H * 2] * (self.CARDS - 1)   # a card's own
        cpu_classes = self.CLASSES[:-1] + [max(self.CLASSES[-1], (max(cpu_asks) + 255) // 256 * 256)]
        cpu = (self._pools(cpu_classes, cpu_asks, CPU_SPARES, max(cpu_asks))
               + "nn__expert_cache_l1__size_mb:%d\n" % ((self.cpu_arena + (256 << 20)) >> 20) + common
               + "nn__expert__types:1\nnn__expert__type0__up_bytes:%d\nnn__expert__type0__down_bytes:%d\n"
                 "nn__expert__type0__slots:%d\n" % (p.up_bytes, p.down_bytes, slots))
        return dict([(k, card) for k in range(self.CARDS)] + [(self.CPU + s, cpu) for s in range(self.CPU_WORKERS)])

    @property
    def CPU_WORKERS(self):
        """The CPU workers: the whole machine's one, or one a socket (`sockets` 2's parts, `experts_sockets` 2's shares)."""
        return max(self.SOCKETS, self.EXPERT_SOCKETS)

    @property
    def ACT_BYTES(self):
        """A socket's activations: every pick's I halves, its own part in their places and zeros elsewhere."""
        return 2 * self.TOPK * self.INTER

    def workers(self):
        """The cards, then the CPU: the whole machine's pool, or with `sockets` 2 a worker a NUMA node."""
        cpus = [(self.m.cpu, 0)] if self.CPU_WORKERS == 1 else [(self.m.cpu, 1 + s) for s in range(self.CPU_WORKERS)]
        return [(self.m.silicon, c) for c in self.CARD_IDS] + cpus

    # ── the load ────────────────────────────────────────────────────────────────────────────────────────────────────
    def load(self, progress=None):
        m = self.m
        if self.GROUPED:                           # refused before a weight is read where two cards cannot reach each other
            m.join_group(0, self.CARDS)
        for k in reversed(range(self.CARDS)):
            m.act_as(k)
            self._dense(k, progress if k == 0 else None)
        self.GLOBAL = {k: v[2] for k, v in self.GLOBAL.items()}       # their bytes the engine's now
        self._cpu_experts(progress)
        self._bindings()
        if self.NGRAM_FROM == "ram":
            self.ng.hold(progress)
        self._ngram_table()
        # ⭐ A SEAT'S NAMES ARE THE PROGRAM'S OWN: the last card's bound first and the programs defined over them, then
        #   each card's seats' frozen in the views their steps run in — a view is a snapshot, which nothing bound after it
        #   reaches (▶ sys's `bindings__viewonly`): a seat past the first has its own names bound over its card's for its
        #   two views and left again. `names` is the view the CPU computes a seat's experts in, `names_s<seat>` the one
        #   the seat's steps run in — which holds that `names` — and card 0's seat 0's are made last, so the bindings as
        #   they stand, and `names`, are seat 0's (▶ qwen4_exp_cpu.lisp)
        self.AT_OF = {}
        for k in reversed(range(self.CARDS)):
            self._card_names(k)
            if k == self.CARDS - 1:
                m.define_programs(self._procedures)
            for seat in reversed(range(self.CARD_SEATS)):
                if seat:
                    self._seat_names(seat, True)
                m.closure_starter_bindings("names")
                m.closure_starter_bindings(self.view_of(k * self.CARD_SEATS + seat))
                if seat:
                    self._seat_names(seat, False)
        self.AT = self.AT_OF[CARD]
        if self.GROUPED:
            m.join_group(0, self.CARDS)
            m.act_as(CARD)
        self._lend()
        self.emb_data = self.emb_lut = None
        self.b.release()                            # every layer's file let go (▶ `Bundle.release`): its pages are
                                                    # the experts' bytes again, copied out of it at the load
        # ⛳ THE TABLE READ INTO THE CACHE LAST, once the layers' files are let go: until then their pages are the
        #   process's, on Windows in its working set while a view of them is open, and a table read before them finds
        #   no room the copy has not taken; read after, its pages are the cache's newest, which the system reuses last
        #   (`REASONED` from Windows' standby list, reused oldest first; Linux's inactive list alike). A table read
        #   through after the boot stays cached on Windows: measurements/2026-11-12_nn185_cache_windows_vm.md.
        if self.NGRAM_FROM == "cache":
            self.ng.warm(progress)

    def _dense(self, k, progress):
        """Card `k`'s dense model, it acting: every layer's matrices — a group's card its part of the heads' — and the
        head's and mixer's."""
        m, b = self.m, self.b
        loader = m.loader()
        for i, l in enumerate(self.run_layers):
            for n in self.names_of(l):
                loader.layer_width(l, self.TYPE[n], 1)
                got = self._part(l, n, k)
                if got is None:
                    loader.load_dense(b, self.PLAN[n], self.TYPE[n], n, l)
                else:
                    loader.load_bytes(self.PLAN[n], self.TYPE[n], l, got[0], got[1])
            if progress:
                progress(i + 1, len(self.run_layers))
        for k, t in self.T_GLOBAL.items():
            data, lut, p = self.GLOBAL[k]
            loader.layer_width(0, t, 1)
            loader.load_bytes(p, t, 0, data, lut)
        if self.TIER_ON:                           # the tier's and the ring's bands a layer, empty at boot
            for l in self.run_layers:
                loader.layer_width(l, self.T_CEXP, self.EXPERTS)
                if self.T_STREAM is not None:
                    loader.layer_width(l, self.T_STREAM, self.EXPERTS)
        if self.T_SLICE is not None:               # the slice a prompt is read layer-major in, its one slot
            loader.layer_width(0, self.T_SLICE, 1)
            self.SLICE_AT = loader.reserve(self.T_SLICE)
            loader.assign(0, self.T_SLICE, 0, self.SLICE_AT)
        if self.T_KV is not None:                  # the full layers' keys and values, a slot a full layer (▶ `_plan`)
            loader.layer_width(0, self.T_KV, len(self.KV_LAYERS))
            for i, l in enumerate(self.KV_LAYERS):
                at = loader.reserve(self.T_KV)
                loader.assign(0, self.T_KV, i, at)
                self.KV_AT[l] = at
        if loader.handed() != 0:
            raise Refused("%d slots were reserved and never published" % loader.handed())

    def _ngram_table(self):
        """⭐ THE N-GRAM ROWS IN THE PROGRAM (▶ nn's `nn__matrix__engram_lookup`): the table's file opened once, every card's —
        or, held in RAM, its address there (nn's A TABLE IN RAM) — and `NGRAM_TABLE` — where its rows lie, the hash's
        multipliers, sizes and offsets, the end of text that stops the look back and what a place past it reads as — so
        a position reads its own rows and a run of tokens is one program (`generate`). A prompt's chunk keeps the host's
        (`prefill`, a chunk at a time)."""
        ng, path = self.ng, os.path.join(self.folder.path, "ngram", "rows.e4m3")
        if ng.ram is not None:
            # the verb copies a row from the address with nothing to stop it past the table's end, as the file's end
            #   stops a read: every head's rows inside the table
            if int((ng.offsets + ng.sizes).max()) > ng.rows_n or int(ng.offsets.min()) < 0:
                raise Refused("the n-gram table's heads reach past its %d rows" % ng.rows_n)
            handle, at = 0, ng.ram.address
        else:
            if set(path) & set(" ()'\"\t"):
                raise Refused("the n-gram table %r holds a character a program cannot name" % path)
            kind, handle = self.m.run("(sys__file__open '%s)" % path)
            if kind != self.m.K["sys__value_int"] or handle == 0:
                raise Refused("the n-gram table %s could not be opened" % path)
            at = 0
        self.m.table("NGRAM_TABLE", [handle, at, ng.width, 0, 0, ng.N, ng.per, ng.eos, ng.eos, 0, repr(float(ng.scale))]
                     + [int(v) for v in ng.mult] + [int(v) for v in ng.sizes.reshape(-1)]
                     + [int(v) for v in ng.offsets.reshape(-1)])

    def _card_names(self, k):
        """Card `k`'s names, bound under the program's: its embedding, its buffers and tables, its handed input's buffers on
        the CPU and its values."""
        m = self.m
        m.act_as(k)
        self.AT = {}
        table = "EMBEDDING"
        self.AT["EMBEDDING"] = m.buffer(self.TABLE_BYTES, table + "_planes", ram=True)
        m.write(self.AT["EMBEDDING"], self.emb_data)
        m.write(self.AT["EMBEDDING"] + self.EMB_DATA_BYTES, self.emb_lut)
        # the table as the matrix a program reads a row of: its codes, then one scale a row
        m.matrix_turboquant(table, table + "_planes", self.EMB_DATA_BYTES // 2, self.EMB_DATA_BYTES // 2, self.VOCAB, self.H, self.EMB_BITS)
        self._buffers()
        if self.T_SLICE is not None:               # the slice's parts, the names the program reads them by (▶ `_plan`):
            #   each a vector of its values as the buffers are (▶ `_buffers`) — the parts of halves fp16 views of the slot,
            #   the fp32 rows and the scratch the slot's bytes as they are
            part = lambda at, size: "(nn__element_cache__view 0 %d 0 %d %d)" % (self.T_SLICE, at, size)
            m.bind_values({name: (part(at, size) if name in RAW_BUFFERS
                                  else "(nn__vector__view %s 0 %d nn__vector__datatype__fp16)" % (part(at, size), size // 2))
                           for name, (at, size) in self.SLICE.items()})
        self._tables()
        self._answer_buffers()                     # `generate`'s OUT and STOP (▶ generate.py)
        if self.TIER_ON:
            self._card_tier(k)
        if self.SOCKETS == 1:
            self._cpu_handed_input_buffers()
        m.act_as(k)
        hp = self.GLOBAL["head"]
        plane = lambda at, n: "(nn__element_cache__view 0 %d 0 %d %d)" % (self.T_GLOBAL["head"], at, n)
        m.bind_values(dict(CARD=k, ASKS_CPU=k == 0, HEAD_CODES=plane(hp.at_up_data, hp.up_data),
                           HEAD_SCALES=plane(hp.at_down_lut, hp.down_lut)))     # a group's CPU asked by card 0 alone
        self.AT_OF[k] = self.AT
        m.act_as(CARD)

    def _card_tier(self, k):
        """Card `k`'s tier (`card_experts_gb`, or `prompt_on` "card"'s staging): each layer's experts tables over the card's
        slots — a position's with its scratch (`exk`), a chunk's with the chunk's (`exkr`) — the tier fed from the CPU's
        memory, streaming through its ring where a prompt's experts are the card's, and the binding."""
        m, e = self.m, self.EPLAN
        for l in self.run_layers:
            cells = [l, self.T_CEXP, e.at_up_lut, e.at_down_data, e.at_down_lut, self.H, self.INTER, self.EXPERTS, self.TOPK,
                     int(self.b.record(l, GU).d), 0, 0, 0, 0, 0, 0]
            # the card's arithmetic in the cell past them (▶ CARD_CELL): exact, or A where the machine's is A
            if self.PROMPT_CARD:
                m.table("exkr%d" % l, ["signs", "card_experts_rows_scratch", "zero_hidden"] + cells + [self.CARD_CELL])
            if self.CARD_GB:
                m.table("exk%d" % l, ["signs", "card_experts_scratch", "zero_hidden"] + cells
                        + [4 if self.EXPERTS_APART else self.CARD_CELL])
        if self.PROMPT_CARD:
            m.array("EXPERTS_CARD_ROWS", ["exkr%d" % l for l in self.run_layers])
        if self.CARD_GB:
            m.array("EXPERTS_TIER", ["exk%d" % l for l in self.run_layers])
        disk = self.EXPERTS_FROM == "disk"
        # over two sockets part s of expert x at x · 2 + s, a part's plan PPLAN's, its down its own rows (▶ `sockets`)
        parted = dict(parts=self.SOCKETS, part_plan=self.PPLAN, gate_row=self.b.record(self.run_layers[0], GU).row_bytes,
                      down_row=self.b.record(self.run_layers[0], DN).row_bytes, down_by_rows=True) if self.SOCKETS > 1 else {}
        expert_tier.tier(m, "tier_card", self.T_CEXP, self.EXPERTS, self.TOPK, self.H, self.INTER, e, self.LAYERS,
                         None if disk else {l: "src%d" % l for l in self.run_layers}, **parted, landing=self.CARD_LANDING,
                         ranks=self.CARDS if self.GROUPED else 1,     # a group's tiers share a layer's picks out
                         stream=self.T_STREAM, slots=dict(worker=self.CPU, type=0) if disk else None,
                         # ⭐ A PROMPT ON THE CARD FROM THE DISK (NN-165): an expert a chunk picks that the cache does not
                         #   hold read into it from the layer's file, a batch ahead of its copy to the ring
                         backings={l: self._backing[(self.CPU, l)] for l in self.run_layers}
                         if disk and self.T_STREAM is not None else None)
        expert_tier.bind(m, {k: "tier_card"}, len(self.workers()))
        # past any chunk's picks of one expert: a prompt's experts through the ring, none promoted by it — the tier is the
        #   positions' to fill
        m.must("(sys__closure_bindings__add %d '%s %d)" % (m.env, expert_tier.THRESHOLD, self.SLICE_ROWS + 1), "the promotion threshold",
               "sys__value_true")

    def _buffers(self):
        m, H, S = self.m, self.H, self.S
        g = self.global_
        signs = 1.0 - 2.0 * np.unpackbits(np.frombuffer(g["__signs__"]["plane"], dtype=np.uint8),
                                          bitorder="little").astype(np.float64)
        given = dict(signs=_half(signs[:512]), ones512=_half(np.ones(512)), signs_across_hidden=_half(np.tile(signs[:512], H // 512)),
                     zero_streams=bytes(S * 2), ones=_half(np.ones(S)),
                     injection_mix=_f32(np.concatenate([np.zeros(2 * self.HC), np.eye(self.HC).reshape(-1)])),
                     injection_mix_rows=_f32(np.tile(np.concatenate([np.zeros(2 * self.HC), np.eye(self.HC).reshape(-1)]), self.CHUNK)),
                     mix_add=_f32([0, 1, 1]), mix_difference=_f32([0, 0, 0, 0, 1, 0, -1, 0]),   # two streams: out_0 = stream_0 - stream_1
                     zero_hidden=bytes(H * 2))
        # ⭐ EACH A VECTOR OF ITS VALUES WHERE nn's VERBS READ IT: nn's typed verbs refuse a buffer nobody typed, so the
        #   buffers of halves are fp16 vectors and eu, the embedding's row decoded and still turned — the program turns it
        #   back itself — a tqfp16 one; the fp32 carriers (the streams, the mixes, the angles, the scores), the signs and
        #   the package's scratch stay buffers, which ai_qwen_4's verbs read raw and the program views typed where an nn
        #   verb reads them. A seat's copy is its name's (▶ `seat_name`).
        for name, n in self.BUFS.items():
            base = _unseated(name).rstrip("0123456789") if name.startswith("angles_rows") else _unseated(name)
            if base == "embedding_row":
                self.AT[name] = m.vector(n // 2, "tqfp16", name, given.get(name))
            elif base in RAW_BUFFERS:
                self.AT[name] = m.buffer(n, name, given.get(name))
            else:
                self.AT[name] = m.vector(n // 2, "fp16", name, given.get(name))
        for name, n in self.STATE.items():
            if name.startswith(("weng", "wtap")):
                continue
            prev2 = _unseated(name) == "previous_tokens"
            self.AT[name] = m.buffer(n, name, self.EOS2 if prev2 else None)
            if not prev2:
                m.zero(self.AT[name], n)
        kv = {}
        for i, l in enumerate(self.KV_LAYERS):     # with a tier, the arena's (▶ `_plan`): bound by their names as planes
            p = self.KVPLAN
            self.AT["kc%d" % l], self.AT["vc%d" % l] = self.KV_AT[l] + p.at_up_data, self.KV_AT[l] + p.at_down_data
            kv["kc%d" % l] = "(nn__element_cache__view 0 %d %d %d %d)" % (self.T_KV, i, p.at_up_data, p.up_data)
            kv["vc%d" % l] = "(nn__element_cache__view 0 %d %d %d %d)" % (self.T_KV, i, p.at_down_data, p.up_data)   # the down half its kv bytes
        if kv:
            m.bind_values(kv)
        for l in self.PLE:                         # the n-gram gate's two norms folded as DeepSeek's runtime folds its q and k
            dec = lambda n: NU.decode_record(*self._layer_record(l, n)).astype(np.float64)
            self.AT["weng%d" % l] = m.buffer(S * 2, "weng%d" % l,
                                            _half((1 + dec("ple.norm_query.weight")) * (1 + dec("ple.norm_key.weight"))))
            taps = dec("ple.conv1d.weight")[:, 0, :]
            for k in range(self.CONV_K):
                self.AT["wtap%d_%d" % (l, k)] = m.buffer(S * 2, "wtap%d_%d" % (l, k), _half(taps[:, k]))
        for seat in range(self.CARD_SEATS):
            m.node_array(self.seat_name("picks", seat), self.TOPK)
        m.node_array("guess", self.GUESS)
        m.node_array("tokens", self.SLICE_ROWS)     # a prompt's chunk's tokens — or a slice's — set by `prefill` before it runs
        for seat in range(self.CARD_SEATS):        # what a seat's steps carry (▶ qwen4_exp.lisp's chain): layer, position, end
            m.node_array(self.seat_name("HERE", seat), 3)

    def _layer_record(self, l, n):
        r = self.b.record(l, n)
        return r.rec, self.b.blob(l)

    def plane(self, l, n, which):
        p = self.PLAN[n]
        at, size = (p.at_up_data, p.up_data) if which == "data" else (p.at_down_lut, p.down_lut)
        return "(nn__element_cache__view %d %d 0 %d %d)" % (l, self.TYPE[n], at, size)

    def gplane(self, k, which):
        p = self.GLOBAL[k]
        at, size = (p.at_up_data, p.up_data) if which == "data" else (p.at_down_lut, p.down_lut)
        return "(nn__element_cache__view 0 %d 0 %d %d)" % (self.T_GLOBAL[k], at, size)

    def _tables(self):
        m, b = self.m, self.b
        for l in self.run_layers:
            have = set(self.names_of(l))
            cells = []
            for key, name, w in CELLS:
                if key == "NGRAM_GATE":
                    cells += ["weng%d" % l if l in self.PLE else 0]
                elif key == "NGRAM_TAP":
                    cells += ["wtap%d_%d" % (l, k) if l in self.PLE else 0 for k in range(self.CONV_K)]
                elif name not in have:
                    cells += [0] * w
                elif w == MATRIX:
                    cells += [self.plane(l, name, "data"), self.plane(l, name, "lut"), int(b.record(l, name).d)]
                else:
                    cells += [self.plane(l, name, "data")]
            m.table("lt%d" % l, cells)
        mixer = "model.language_model.hyper_connection_mixer."
        head = [0] * TABLE_CELLS
        head[AT["MIXER_NORM"]] = self.gplane(mixer + "hc_norm.weight", "data")
        for key, n in (("MIXER_DOWN", "input_mix_weight_down.weight"), ("MIXER_UP", "input_mix_weight_up.weight")):
            head[AT[key]:AT[key] + 3] = [self.gplane(mixer + n, "data"), self.gplane(mixer + n, "lut"), self.MIXER_BITS[n]]
        m.table("HEAD_TABLE", head)
        # the shape ai_qwen_4's verbs read (▶ its contracts/objects/layer.cuh): the buffers, the integers, the epsilon
        shape = [self.H, self.HC, self.R, self.KH, self.VH, self.LD, self.QH, self.KVH, self.AD, self.ROT, self.INTER,
                 self.EXPERTS, self.HANDED_INPUT_ROW]
        qsa = [self.THETA, self.IH, self.ID, self.RATIO, self.BUDGET]
        rows_qsa = qsa + [min(self.SPARSE_ROWS, self.CHUNK)]            # the rows past the window at once (▶ SPARSE_ROWS)
        m.table("LAYER_SHAPE", ["signs", "ones", "layer_scratch", "angles", "attention_scores", "injection_mix"] + shape + [1] + qsa + [1] + [repr(float(self.EPSILON))])
        m.table("ROWS_SHAPE", ["signs", "ones", "rows_scratch", "angles_rows", "attention_scores_rows", "injection_mix_rows"] + shape + [self.CHUNK] + rows_qsa
                + [repr(float(self.EPSILON))])
        if self.STREAM_ON:                               # a slice's chunk c's shape: its own angles (▶ `rows_slice`)
            for c in range(1, self.SLICE_CHUNKS):
                m.table("ROWS_SHAPE%d" % c, ["signs", "ones", "rows_scratch", "angles_rows%d" % c, "attention_scores_rows", "injection_mix_rows"] + shape + [self.CHUNK] + rows_qsa
                        + [repr(float(self.EPSILON))])
            m.array("ROWS_SHAPES", ["ROWS_SHAPE"] + ["ROWS_SHAPE%d" % c for c in range(1, self.SLICE_CHUNKS)])
            m.array("ANGLES_ROWS_OF_CHUNK", ["angles_rows"] + ["angles_rows%d" % c for c in range(1, self.SLICE_CHUNKS)])
        for seat in range(1, self.CARD_SEATS):           # a seat's own position shape: its angles
            m.table(self.seat_name("LAYER_SHAPE", seat), ["signs", "ones", "layer_scratch", self.seat_name("angles", seat), "attention_scores", "injection_mix"] + shape
                    + [1] + qsa + [1] + [repr(float(self.EPSILON))])
        m.array("TABLES", ["lt%d" % l for l in self.run_layers])
        m.array("ATTENTION_AT", [self.kinds[l] == "f" for l in self.run_layers])
        m.array("NGRAM_AT", [l in self.PLE for l in self.run_layers])
        # the next layer's place in RUN, where its experts are read ahead (`experts_ahead`); 0 where none — the last
        m.array("AHEAD_NEXT", [i + 1 if self.AHEAD is not None and i + 1 < len(self.run_layers) else 0
                               for i in range(len(self.run_layers))])
        for arr, fmt, kind in (("DELTANET_STATES", "s32_%d", "d"), ("CONVOLUTION_WINDOWS", "cwin%d", "d"), ("KEY_CACHES", "kc%d", "f"), ("VALUE_CACHES", "vc%d", "f"),
                               ("INDEXER_KEYS", "ik%d", "f"), ("INDEXER_BLOCKS", "ip%d", "f")):
            for seat in range(self.CARD_SEATS):
                m.array(self.seat_name(arr, seat),
                        [self.seat_name(fmt % l, seat) if self.kinds[l] == kind else 0 for l in self.run_layers])
        for seat in range(self.CARD_SEATS):
            m.array(self.seat_name("NGRAM_HISTORIES", seat),
                    [self.seat_name("gvn%d" % l, seat) if l in self.PLE else 0 for l in self.run_layers])

    def _expert_pieces(self, view, l, x, part):
        """Expert `x` of layer `l` as its slot's four pieces (▶ `experts_file`), the runs of the layer `view` it lies in."""
        b, p, out = self.b, self.EPLAN, []
        for rec, data_into, lut_into in ((b.record(l, GU), p.at_up_data, p.at_up_lut),
                                         (b.record(l, DN), p.at_down_data, p.at_down_lut)):
            (d, nd), (s, ns) = rec.expert_spans(x, self.EXPERTS)
            out += [(data_into, view[d:d + nd]), (lut_into, view[s:s + ns])]
        return out

    def _cpu_experts(self, progress):
        """The CPU worker: every layer's experts in its memory, or a cache of them read from their file; the
        scratch every card's handed input shares (▶ `_cpu_handed_input_buffers` for a card's own) and each layer's experts table
        (ai_qwen_3's cells)."""
        m, H, e, CPU = self.m, self.H, self.EPLAN, self.CPU
        layers = self.run_layers
        if self.SOCKETS > 1:
            return self._socket_experts(progress)
        backing = self._backing = {}
        if self.EXPERTS_FROM == "disk":
            backing = self._backing = experts_file.cache_experts(m, self.b, [(CPU, 0, 1)], e, layers, self.EXPERTS,
                                                                 self.experts_dir, self._expert_pieces, layers,
                                                                 progress=progress)
        else:
            # each CPU worker its share — every expert on one, a socket's with `experts_sockets` — a layer at a time for all
            #   of them, so a layer's file is read once; an expert's slot its number past its share's first
            loaders = {}
            for s in range(self.EXPERT_SOCKETS):
                m.act_as(CPU + s)
                loaders[s] = m.loader()
            self.SRC = {}                          # every expert's address in the CPU's memory: what a card's tier copies
            for i, l in enumerate(layers):
                self.SRC[l] = []
                for s, (first, count) in enumerate(self.SHARES):
                    m.act_as(CPU + s)
                    loaders[s].layer_width(l, 0, count)
                    self.SRC[l] += [loaders[s].load_expert(self.b, e, 0, l, x, self.EXPERTS, slot=x - first)
                                    for x in range(first, first + count)]
                if progress:                       # the experts' load said a layer at a time, on a line of its own
                    progress(i + 1, len(layers), "experts")
            for s in range(self.EXPERT_SOCKETS):
                m.act_as(CPU + s)
                if loaders[s].handed() != 0:
                    raise Refused("%d expert slots were reserved and never published" % loaders[s].handed())
        signs = 1.0 - 2.0 * np.unpackbits(np.frombuffer(self.global_["__signs__"]["plane"], dtype=np.uint8),
                                          bitorder="little").astype(np.float64)
        # each CPU worker's tables over its experts — with `experts_sockets` a socket's over its share, which its table
        #   counts, and its own copy of the card's picks in the share's numbers (the first socket's names the one worker's)
        for s, (first, count) in enumerate(self.SHARES):
            nm = lambda name: self._socket_name(name, s)      # noqa: E731
            m.act_as(CPU + s)
            m.buffer(1024, nm("c_signs"), _half(signs[:512]))
            m.buffer(H * 2, nm("c_zero"), _half(np.zeros(H)))
            m.buffer(131072, nm("c_scratch"))
            m.buffer(self.RSCRATCH, nm("c_rscratch"))
            if self.EXPERT_SOCKETS > 1:
                m.node_array(nm("c_picks"), self.TOPK)
            for l in layers:
                cells = [nm("c_signs"), nm("c_scratch"), nm("c_zero"), l, 0, e.at_up_lut, e.at_down_data, e.at_down_lut,
                         H, self.INTER, count, self.TOPK, int(self.b.record(l, GU).d), backing.get((CPU, l), 0)]
                position = 4 if self.EXPERTS_APART else self.CPU_CELL      # a position's products apart (▶ EXPERTS_APART)
                m.table(nm("exc%d" % l), cells + ([0] * (19 - len(cells)) + [position] if position else []))
                # a prompt's: the chunk's scratch in place of a position's, and its products in the position's arithmetic
                #   (ai_qwen_3's AI_QWEN_3__EXP__INT8, here always given: absent, a prompt's rows would be in integers
                #   whatever a position's are)
                rows = [nm("c_rscratch") if c == nm("c_scratch") else c for c in cells]
                m.table(nm("exrc%d" % l), rows + [0] * (19 - len(rows)) + [self.CPU_CELL])
            m.array(nm("EXPERTS_CPU"), [nm("exc%d" % l) for l in layers])
            m.array(nm("EXPERTS_CPU_ROWS"), [nm("exrc%d" % l) for l in layers])
        m.act_as(CPU)
        if self.TIER_ON and self.EXPERTS_FROM != "disk":     # from the disk the tier reads the cache's slots (NN-164)
            for l in layers:
                m.array("src%d" % l, self.SRC[l])
        m.act_as(CARD)

    def _cpu_handed_input_buffers(self):
        """A card's own buffers on the CPU worker, under the program's names (▶ `_card_names`): the handed input copied across and
        the routed sum, a seat's each, and a prompt chunk's handed-input rows and routed rows. The CPU computes one card's at a
        time, so the experts' scratch is every card's."""
        m, H = self.m, self.H
        m.act_as(self.CPU)
        m.buffer(2 * (H + 16), "cpu_handed_input")
        m.buffer(self.ROUTED_BYTES, "cpu_routed")             # the routed sum — or with EXPERTS_APART the picks' products
        for seat in range(1, self.CARD_SEATS):         # a seat's own handed input and routed sum past the first (▶ its view)
            m.buffer(2 * (H + 16), self.seat_name("cpu_handed_input", seat))
            m.buffer(H * 2, self.seat_name("cpu_routed", seat))
        m.buffer(self.CHUNK * self.HANDED_INPUT_ROW, "cpu_handed_inputs")
        m.buffer(self.CHUNK * H * 2, "cpu_routed_rows")
        if self.EXPERT_SOCKETS > 1:                # each socket past the first its own, and the program's arrays of them
            for s in range(1, self.EXPERT_SOCKETS):
                m.act_as(self.CPU + s)
                for name, nbytes in (("cpu_handed_input", 2 * (H + 16)), ("cpu_routed", self.ROUTED_BYTES), ("cpu_handed_inputs", self.CHUNK * self.HANDED_INPUT_ROW),
                                     ("cpu_routed_rows", self.CHUNK * H * 2)):
                    m.buffer(nbytes, self._socket_name(name, s))
            for array, name in (("SOCKET_HANDED_INPUT", "cpu_handed_input"), ("SOCKET_ROUTED", "cpu_routed"), ("SOCKET_PICKS", "c_picks"),
                                ("SOCKET_EXPERTS", "EXPERTS_CPU")):
                m.array(array, [self._socket_name(name, s) for s in range(self.EXPERT_SOCKETS)])
            m.array("SOCKET_FIRST", [first for first, count in self.SHARES])
            m.array("SOCKET_COUNT", [count for first, count in self.SHARES])
            m.act_as(self.CPU)

    @staticmethod
    def _socket_name(name, s):
        """A CPU worker's buffer's or table's name on socket `s` (`experts_sockets`): the first socket's are the one CPU
        worker's names."""
        return name if s == 0 else "%s_%d" % (name, s)

    def _socket_experts(self, progress):
        """Each socket's part of every layer's experts in its own memory (`sockets` 2), a layer at a time for both so a
        layer's file is read once; its buffers and each layer's experts table, the part's cells after the fixed ones."""
        m, H, p, P, CPU = self.m, self.H, self.PPLAN, self.SOCKETS, self.CPU
        loaders = {}
        for s in range(P):
            m.act_as(CPU + s)
            loaders[s] = m.loader()
        self.SRC = {}                              # (layer, socket) -> every expert's part's address: what a card's tier stitches
        for i, l in enumerate(self.run_layers):
            for s in range(P):
                m.act_as(CPU + s)
                loaders[s].layer_width(l, 0, self.EXPERTS)
                self.SRC[(l, s)] = [loaders[s].load_expert_part(self.b, p, 0, l, x, s, P, self.EXPERTS)
                                    for x in range(self.EXPERTS)]
            if progress:
                progress(i + 1, len(self.run_layers))
        signs = 1.0 - 2.0 * np.unpackbits(np.frombuffer(self.global_["__signs__"]["plane"], dtype=np.uint8),
                                          bitorder="little").astype(np.float64)
        for s in range(P):
            m.act_as(CPU + s)
            if loaders[s].handed() != 0:
                raise Refused("%d expert slots were reserved and never published on socket %d" % (loaders[s].handed(), s))
            m.buffer(1024, "c_signs%d" % s, _half(signs[:512]))
            m.buffer(H * 2, "c_zero%d" % s, _half(np.zeros(H)))
            m.buffer(2 * (H + 16 + self.INTER), "cpu_handed_input%d" % s)
            m.buffer(self.ACT_BYTES, "cpu_activations%d" % s)
            m.buffer(self.ACT_BYTES, "cpu_other_activations%d" % s)
            m.buffer(self.ROUTED_BYTES, "cpu_routed%d" % s)     # its rows of the routed sum — or its picks' products apart
            m.buffer(131072, "c_scratch%d" % s)
            for l in self.run_layers:
                m.table("exc%d_%d" % (l, s), ["c_signs%d" % s, "c_scratch%d" % s, "c_zero%d" % s, l, 0, p.at_up_lut,
                                              p.at_down_data, p.at_down_lut, H, self.INTER, self.EXPERTS, self.TOPK,
                                              int(self.b.record(l, GU).d), 0, s, P, 4 if self.EXPERTS_APART else self.CPU_CELL])
            m.array("SOCKET_PART_EXPERTS%d" % s, ["exc%d_%d" % (l, s) for l in self.run_layers])
        for name, base in (("SOCKET_PART_EXPERTS", "SOCKET_PART_EXPERTS"), ("SOCKET_PART_HANDED_INPUT", "cpu_handed_input"),
                           ("SOCKET_PART_ACTIVATIONS", "cpu_activations"), ("SOCKET_PART_OTHER", "cpu_other_activations"),
                           ("SOCKET_PART_ROUTED", "cpu_routed")):
            m.array(name, ["%s%d" % (base, s) for s in range(P)])
        if self.TIER_ON:                           # a card's tier's sources: part s of expert x at x · P + s (▶ nn's SOURCES)
            m.act_as(CPU)
            for l in self.run_layers:
                m.array("src%d" % l, [self.SRC[(l, s)][x] for x in range(self.EXPERTS) for s in range(P)])
        m.act_as(CARD)
        m.array("SOCKET", [CPU + s for s in range(P)])

    def _bindings(self):
        """The values every card's program reads alike — a card's own, CARD and its head's planes, are its names'
        (▶ `_card_names`)."""
        H, S = self.H, self.S
        self.m.array("RANK_BLOCKS", list(self.RANK_BLOCKS))   # the rank's turn, block by block (▶ the program's rotate_rank)
        values = dict(HIDDEN=H, STREAMS=self.HC, STREAMS_WIDTH=S, RANK=self.R, RANK_BLOCK_COUNT=len(self.RANK_BLOCKS), DELTANET_KEY_HEADS=self.KH, DELTANET_VALUE_HEADS=self.VH,
                      DELTANET_HEAD_DIM=self.LD, DELTANET_KEY_WIDTH=self.KEY, DELTANET_VALUE_WIDTH=self.VAL, CONVOLUTION_CHANNELS=self.CONV_CH,
                      QUERY_HEADS=self.QH, KV_HEADS=self.KVH, HEAD_DIM=self.AD, QUERY_WIDTH=self.QH * self.AD, KV_WIDTH=self.KVH * self.AD, ROTARY=self.ROT,
                      THETA=self.THETA, EXPERTS=self.EXPERTS, TOPK=self.TOPK, INTERMEDIATE=self.INTER, VOCAB=self.VOCAB, EPSILON=self.EPSILON,
                      RUN=len(self.run_layers), CONVOLUTION_TAPS=self.CONV_K, DILATION=self.DIL, HIDDEN_BYTES=2 * H,
                      HANDED_INPUT_BYTES=2 * (H + 16), CPU=self.CPU, CARDS=self.CARDS, SOCKETS=self.SOCKETS, ACTIVATION_BYTES=self.ACT_BYTES,
                      EXPERT_SOCKETS=self.EXPERT_SOCKETS, EXPERTS_APART=self.EXPERTS_APART,
                      PRODUCTS_FLOATS=self.PRODUCTS_FLOATS, PRODUCTS_BYTES=self.PRODUCTS_BYTES,
                      VERBS=self.VERBS, SEATS=self.CARD_SEATS, PROMPT_CARD=self.PROMPT_CARD, CARD_TIER=self.CARD_GB > 0,
                      GROUPED=self.GROUPED, GROUP=0,
                      STREAM=self.STREAM_ON,
                      STOPS=STOPS_MOST,
                      NOTE_STREAM=expert_tier.NOTE_STREAM,
                      QUARTER=1.0 / self.HC, TWO=2.0, NEG=-1.0, GATE_SIGMOID=1,
                      EMB_HALVES=self.EMB_ROW_BYTES // 2, EMB_SCALES=self.EMB_DATA_BYTES // 2, EMB_BITS=self.EMB_BITS,
                      HEAD_BITS=self.HEAD_BITS, GUESS=self.GUESS, AHEAD=self.AHEAD or 0,
                      HANDED_INPUT_ROW=self.HANDED_INPUT_ROW, HANDED_INPUT_HALVES=self.HANDED_INPUT_ROW // 2, HANDED_INPUT_PICKS_AT=self.HANDED_INPUT_ROW - 8 * self.TOPK,
                      HANDED_INPUT_WEIGHTS_AT=2 * H)
        values.update({"C_" + k: v for k, v in AT.items()})
        self.m.bind_values(values)
        # each layer's front, the procedure the program chooses for it when it loads (▶ qwen4_exp.lisp's end) — every
        #   card's alike, so bound once, under every card's names
        for name in ("FRONTS", "PLAIN_FRONTS"):
            self.m.node_array(name, len(self.run_layers))

    def _procedures(self):
        """The program: `lisp/qwen4_exp.lisp`, the closure forms the card hands the CPU, and `generate` (▶
        `Machine.define_programs`)."""
        self.m.worker_moved = {1: self.CPU}               # the file's worker 1 the CPU, after the cards
        self.m.load_source(self.folder.program("qwen4_exp"))
        self.m.load_source(self.folder.program("qwen4_exp_cpu"))
        self.m.load_source(self.folder.program("generate"))

    # ── a conversation's state ──────────────────────────────────────────────────────────────────────────────────────
    active_lora = None                             # no adapter: the session's `_activate` loads none

    def state_regions(self, length, where=None):
        """(address, bytes) of everything a conversation of `length` positions has written: each DeltaNet layer's state
        and window whole, each attention layer's key and value rows `0..length` and its indexer's — a position's key `0..length`,
        a block's for the blocks finished in them — the n-gram layer's normalised gated
        values `0..length` (its convolution reads back over them), and the two tokens the hash reads next. `where`: each
        buffer's address — card 0's by default; a table of zeros answers the sizes before the boot."""
        at = self.AT if where is None else where
        rows = dict(kc=self.KVH * self.AD * 2, vc=self.KVH * self.AD * 2, ik=self.ID * 2, gvn=self.S * 2)
        out = []
        for name, n in self._own_state():
            key = next((k for k in rows if name.startswith(k)), None)
            if name.startswith("ip"):                # the indexer's block keys: the blocks `length` positions finished
                out.append((at[name], (length // self.RATIO) * self.ID * 2))
            else:
                out.append((at[name], length * rows[key] if key else n))
        return out

    def _own_state(self):
        """(name, bytes) of a conversation's state, a card's seat 0's names (a seat's are `seat_name` of them)."""
        return ([(name, n) for name, n in self.STATE.items()
                 if not name.startswith(("weng", "wtap"))
                 and not any(name.endswith("_s%d" % k) for k in range(1, self.CARD_SEATS))]
                + [(k % l, self.KV_BYTES) for l in self.KV_LAYERS for k in ("kc%d", "vc%d")])

    def seat_state_regions(self, length, seat):
        """`state_regions` of seat `seat`'s conversation: its own buffers, on its card."""
        card, local = self.place(seat)
        return self.state_regions(length, where={name: self.AT_OF[card][self.seat_name(name, local)]
                                                 for name, _ in self._own_state()})

    # ── seats ───────────────────────────────────────────────────────────────────────────────────────────────────────
    SEATS_MOST = 4
    PARKS = True                                   # a conversation's state reads off the card and back (▶ the session)
    # ⭐ EVERY SEAT STEPS ON ITS OWN (⚖ 2026-11-04 the resident machine, qwen4_exp.lisp's chain): a seat's position and
    #   prompt run on its card's worker in its own view (`step`, `prefill`), so the session drives each seat from a thread
    #   of its own
    ALONE = True

    @property
    def SEAT(self):
        """The seat `on_seat` chose on this thread, 0 where it chose none: each seat's thread steps its own."""
        return getattr(self.__dict__.setdefault("_seat_thread", threading.local()), "seat", 0)

    @SEAT.setter
    def SEAT(self, seat):
        self.__dict__.setdefault("_seat_thread", threading.local()).seat = seat
    # what a seat's view binds (▶ `load`): the names its programs read a conversation by, what its steps carry, the
    #   logits its head leaves, and its handed input and routed sum on the CPU
    SEAT_NAMES = ("streams", "handed_input", "picks", "expert_input", "expert_input_rotated", "expert_injection", "shared_output", "ngram_row", "previous_tokens", "angles", "LAYER_SHAPE", "DELTANET_STATES", "CONVOLUTION_WINDOWS", "KEY_CACHES", "VALUE_CACHES",
                  "INDEXER_KEYS", "INDEXER_BLOCKS",
                  "NGRAM_HISTORIES", "HERE", "logits_h", "cpu_handed_input", "cpu_routed")
    SEAT_BUFS = ("streams", "handed_input", "expert_input", "expert_input_rotated", "expert_injection", "shared_output", "ngram_row", "angles", "logits_h")

    @staticmethod
    def seat_name(name, seat):
        """A card's seat `seat`'s own name for a buffer, a table or an array: seat 0's is the name itself."""
        return name if seat == 0 else "%s_s%d" % (name, seat)

    def place(self, seat):
        """Seat `seat`'s card and its seat on that card."""
        return divmod(seat, self.CARD_SEATS)

    def view_of(self, seat):
        """The view seat `seat`'s steps run in (▶ `load`)."""
        return "names_s%d" % seat

    def _seat_names(self, seat, enter):
        """A card's seat `seat`'s own names bound over the program's — or left again — for its views (▶ `load`)."""
        m = self.m
        if enter:
            text = " ".join("(sys__closure_bindings__add %d '%s %s)" % (m.env, n, self.seat_name(n, seat)) for n in self.SEAT_NAMES)
        else:
            text = " ".join("(sys__closure_bindings__remove %d '%s)" % (m.env, n) for n in self.SEAT_NAMES)
        m.must("(begin %s (< 0 1))" % text, "seat %d's names" % seat, "sys__value_true")

    def _at(self, name, seat=None):
        """The address of seat `seat`'s own `name` — the seat `on_seat` chose's by default."""
        card, local = self.place(self.SEAT if seat is None else seat)
        return self.AT_OF[card][self.seat_name(name, local)]

    @contextlib.contextmanager
    def on_seat(self, seat):
        """What runs inside runs on seat `seat`'s conversation — its reset, its prompt, its steps — and on seat 0 after."""
        if not 0 <= seat < self.VIEWS:
            raise Refused("seat %r of %d" % (seat, self.VIEWS))
        was, self.SEAT = self.SEAT, seat
        try:
            yield self
        finally:
            self.SEAT = was

    # ── a position ──────────────────────────────────────────────────────────────────────────────────────────────────
    def reset(self):
        """A new conversation on the seat `on_seat` chose — a group's on every card: every state buffer zeroed, the tokens
        before position 0 the hash's end of text."""
        lent = set(k % l for l in self.KV_LAYERS for k in ("kc%d", "vc%d")) if self.LEND else set()

        def one():
            for name, n in self._own_state():
                if name not in lent:               # lent rows are the tier's; a position reads only rows written before it
                    self.m.zero(self._at(name), n)
            self.m.write(self._at("previous_tokens"), self.EOS2)
        self._in_group(one)
        self._lend_room(0, exact=True)

    def state_write(self, length, blobs):
        """A conversation's state, as `state_regions` lays it out, written back — its rows withheld from the tier first."""
        self._lend_room(length, exact=True)
        for (at, _), blob in zip([r for r in self.state_regions(length) if r[1]], blobs):
            self.m.write(at, blob)

    # ── the full layers' unreached rows lent to the tier (NN-250, as Inkling's and Qwen's NN-93) ───────────────────
    # ⚖ 2026-10-17: *"progressively shrink the l1 cache as the context grows, maybe in chunks of 8k tokens"*. The rows past
    # a conversation's length are memory nothing reads: the tier holds experts there, slots numbered from each region's
    # end, and gives back LEND_CHUNK rows' worth before a conversation reaches them — `_lend_room` before every write,
    # and when a conversation comes onto the card (`reset`, `state_write`) the slots its length leaves are lent again.
    LEND_CHUNK = 8192

    def _lend(self):
        """The tier lent every full layer's keys' and values' tail — the regions' ends on the slots' alignment, each `depth`
        slots deep — then all of them live, the cache holding nothing yet."""
        L, b = self.LEND, self.EPLAN.slot_bytes
        if L is None:
            return
        starts = [self.AT[k % l] for l in self.KV_LAYERS for k in ("kc%d", "vc%d")]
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
        self._lend_room(0, exact=True)

    def _lend_room(self, n, exact=False):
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

    def generate(self, token, pos, n, stop=(), sampler=None, lag=0):
        """`Generates.generate`, the rows its tokens write withheld from the tier first."""
        self._lend_room(pos + min(n, GENERATE_MOST) + 2)
        return Generates.generate(self, token, pos, n, stop, sampler, lag)

    def _in_group(self, fn):
        """⭐ A GROUP'S SEATS IN STEP (`tensor_parallel`): `fn()` on card 0's seat here and on every other card's from a thread
        of its own, at once — the same tokens, so the group's reduces meet — and card 0's answer. Elsewhere, or on a card
        past the first, `fn()` alone."""
        if not self.GROUPED or self.SEAT != 0:
            return fn()
        failed = []

        def other(k):
            try:
                with self.on_seat(k):
                    fn()
            except BaseException as ex:            # noqa: BLE001 — said by card 0's thread, after every card's
                failed.append(ex)
        threads = [threading.Thread(target=other, args=(k,), daemon=True) for k in range(1, self.CARDS)]
        for t in threads:
            t.start()
        try:
            out = fn()
        finally:
            for t in threads:
                t.join()
        if failed:
            raise failed[0]
        return out

    @staticmethod
    def _end(greedy, head):
        """A card section's end (▶ qwen4_exp.lisp `ends`): 1 the greedy head, 2 the logits left, 0 none."""
        return (1 if greedy else 2) if head else 0

    def step(self, token, pos, greedy=True, sample=None, lag=0, head=True):
        """One position on the seat `on_seat` chose, on its card's worker in its view: the token in, the next greedy token
        out — or the logits left (`greedy` false) for a host's sampler, or nothing (`head` false: a prompt's inner
        positions). The program reads the token's n-gram rows itself (▶ `_ngram_table`), from the two before it in
        `previous_tokens`, the conversation's state on the card."""
        if pos >= self.max_context:
            raise Refused("position %d is past the context of %d" % (pos, self.max_context))
        if sample is not None:
            raise Refused("this program's head is the greedy one or the logits: no sampler on the card yet")
        self._lend_room(pos + 1)
        e = self._end(greedy, head)
        # ⭐ A CHAIN OF STEPS (▶ qwen4_exp.lisp's chain), the last answering; the experts over two sockets a position whole,
        #   and a group's (its one conversation needs no other seat's steps between its own)
        text = ("(chain_position %d %d %d)" % (token, pos, e) if self.SOCKETS == 1 and not self.GROUPED
                else "(begin (position %d %d) (ends %d))" % (token, pos, e))
        return self._in_group(lambda: self.m.run_in(self.place(self.SEAT)[0], self._inline(text),
                                                    view=self.view_of(self.SEAT))[1])

    def _inline(self, text):
        """A seat's program run inline (NN-159): it keeps its card's scratch between its verbs, so with seats no slice gives
        its worker to another seat's step in the middle of it, nor does a wait park it there (▶ sys's
        `sys__scheduler__compute_inline`). One seat runs as it is."""
        return "(sys__scheduler__compute_inline '%s)" % text if self.SEATS > 1 else text

    def prefill(self, tokens, first, greedy=True, sample=None, rows=True, **_):
        """Positions `first ..` for `tokens`, the next token from the last: a CHUNK at a time as rows (the program's
        `prompt_rows`: each layer over the chunk before the next, the routed experts once over its rows — on the card from
        `card_from` rows where `prompt_on` has them there, else on the CPU), or with `rows` false — or the experts over two
        sockets, whose parts have no rows form yet — a position at a time. The host's part of a chunk first: its n-gram
        rows into `ngram_rows` — the hash's two tokens before it from `previous_tokens`, which the chunk's last two then replace — and its
        tokens into `tokens`."""
        tokens = [int(t) for t in tokens]
        if first + len(tokens) > self.max_context:
            raise Refused("positions %d .. %d pass the context of %d" % (first, first + len(tokens) - 1, self.max_context))
        if sample is not None:
            raise Refused("this program's head is the greedy one or the logits: no sampler on the card yet")
        self._lend_room(first + len(tokens))
        out = None
        if not rows or self.SOCKETS > 1 or len(tokens) < self.ROWS_FROM:
            for i, t in enumerate(tokens):
                out = self.step(t, first + i, greedy=greedy, head=i == len(tokens) - 1)
            return out
        card = self.place(self.SEAT)[0]
        with self._card_locks[card]:
            if self.STREAM_ON and len(tokens) >= self.CARD_FROM:
                return self._prompt_slices(tokens, first, greedy, card)
            return self._prompt_rows(tokens, first, greedy, card)

    def _ngram_rows_at(self, card):
        """Where card `card`'s prompt n-gram rows lie: the slice's part of its slot, else the buffer."""
        return self.SLICE_AT + self.SLICE["ngram_rows"][0] if self.SLICE_AT is not None else self.AT_OF[card]["ngram_rows"]

    def _ngrams_ahead(self, span):
        """A prompt's n-gram rows read `span` positions ahead (▶ `_PromptNgrams`), taken by every card `_in_group` runs it
        on."""
        return _PromptNgrams(self.ng, span, self.CARDS if self.GROUPED and self.SEAT == 0 else 1)

    def _prompt_slices(self, tokens, first, greedy, card):
        """`_slices` on card `card`'s seat — a group's on every card at once (▶ `_in_group`)."""
        ahead = self._ngrams_ahead(self.CHUNK * self.SLICE_CHUNKS)
        try:
            return self._in_group(lambda: self._slices(tokens, first, greedy, self.place(self.SEAT)[0], ahead))
        finally:
            ahead.close()

    def _slices(self, tokens, first, greedy, card, ahead):
        """⭐ `prefill`'s slices (`stream`, NN-225) on card `card`, which the caller holds: SLICE_CHUNKS chunks at a time
        through every layer at once (the program's `rows_slice`) — the host's part of a slice first, as a chunk's: its
        n-gram rows into `ngram_rows` (`ahead`'s, the next slice's read while this one is computed), its tokens into `tokens`, a
        chunk's a program."""
        out = None
        prev2 = self._at("previous_tokens")
        back = [int(t) for t in np.frombuffer(self.m.read(prev2, 8), dtype="<i4")]
        span = self.CHUNK * self.SLICE_CHUNKS
        for a in range(0, len(tokens), span):
            part = tokens[a:a + span]
            seen = back + part
            after = seen[-2:] + tokens[a + span:a + 2 * span] if a + span < len(tokens) else None
            self.m.write(self._ngram_rows_at(card), ahead.rows(a, seen, after))
            back = seen[-2:]
            self.m.write(prev2, np.array(back, dtype="<i4").tobytes())
            for c0 in range(0, len(part), self.CHUNK):
                given = " ".join("(sys__node_array__set tokens %d %d)" % (c0 + r, t)
                                 for r, t in enumerate(part[c0:c0 + self.CHUNK]))
                self.m.run_in(card, self._inline("(begin %s 0)" % given), view=self.view_of(self.SEAT))
            k = -(-len(part) // self.CHUNK)
            last = a + len(part) == len(tokens)
            out = self.m.run_in(card, self._inline("(begin (rows_slice %d %d %d %d) (ends %d))"
                                                   % (first + a, k, len(part) - (k - 1) * self.CHUNK, self.CHUNK,
                                                      self._end(greedy, last))),
                                view=self.view_of(self.SEAT))[1]
            progress.read(a + len(part))
        return out

    def _prompt_rows(self, tokens, first, greedy, card):
        """`_rows` on card `card`'s seat — a group's on every card at once (▶ `_in_group`)."""
        ahead = self._ngrams_ahead(self.CHUNK)
        try:
            return self._in_group(lambda: self._rows(tokens, first, greedy, self.place(self.SEAT)[0], ahead))
        finally:
            ahead.close()

    def _rows(self, tokens, first, greedy, card, ahead):
        """`prefill`'s chunks on card `card`, which the caller holds — their n-gram rows `ahead`'s."""
        out = None
        prev2 = self._at("previous_tokens")
        back = [int(t) for t in np.frombuffer(self.m.read(prev2, 8), dtype="<i4")]
        for a in range(0, len(tokens), self.CHUNK):
            part = tokens[a:a + self.CHUNK]
            seen = back + part
            after = seen[-2:] + tokens[a + self.CHUNK:a + 2 * self.CHUNK] if a + self.CHUNK < len(tokens) else None
            self.m.write(self._ngram_rows_at(card), ahead.rows(a, seen, after))
            back = seen[-2:]
            self.m.write(prev2, np.array(back, dtype="<i4").tobytes())
            last = a + len(part) == len(tokens)
            on = int(self.PROMPT_CARD and len(part) >= self.CARD_FROM)
            if not on and self.EXPERT_SOCKETS > 1:
                raise Refused("with the experts a socket each a chunk's experts are the card's (card_from 1)")
            given = " ".join("(sys__node_array__set tokens %d %d)" % (r, t) for r, t in enumerate(part))
            out = self.m.run_in(card, self._inline("(begin %s (prompt_rows %d %d %d) (ends %d))"
                                                   % (given, first + a, len(part), on, self._end(greedy, last))),
                                view=self.view_of(self.SEAT))[1]
            progress.read(a + len(part))
        return out

    def _run(self, text, what):
        """`generate`'s program (▶ generate.py) on the seat `on_seat` chose, on its card's worker in its view — the CPU
        worker takes each layer's experts — its answer."""
        card = self.place(self.SEAT)[0]
        with self._card_locks[card]:
            return self._in_group(lambda: self.m.run_in(self.place(self.SEAT)[0], self._inline(text),
                                                        view=self.view_of(self.SEAT))[1])

    def logits(self, seat=None):
        """The logits a head left on seat `seat`'s card — the seat `on_seat` chose's by default."""
        return np.frombuffer(self.m.read(self._at("logits_h", seat), self.VOCAB * 2), dtype="<f2").astype(np.float32)
