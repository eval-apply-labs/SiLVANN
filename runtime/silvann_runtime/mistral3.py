"""MINISTRAL 3 — Mistral's dense models (the 14B; the 8B and 3B are the same shape), on one card, as nn's own words.

A layer is grouped-query attention and a SwiGLU MLP, each behind an RMS norm with a plain gain, and nothing else: no
gate on the attention, no norm on its queries and keys. So no package of its own — every step is one of nn's words:
```
  rmsnorm · rotate · q k v (v straight into its cache row) · RoPE on q, and on k into its cache row · attention over
  every position so far · rotate · o · residual · rmsnorm · rotate · gate up · swiglu · rotate · down · residual
```
— each matrix packed and read through `nn__turboquant__gemv`, whose input is rotated as the pack rotated its columns.
The PROGRAM is Lisp, written by hand — `lisp/mistral3.lisp`, which the model folder carries and the boot reads — `layers`
a loop over the layers; a token is one short program, `(begin (position tok pos) (head))`, and an answer is `generate`
(▶ `generate`), the same a token at a time on the card until an end token. The embedding is a table in RAM the card
reads a row of: only a row crosses — or, `embed_on` "cpu", the CPU worker's table, the CPU decoding the row.

⭐ YaRN, WORKED OUT BY THE HOST AT BOOT: the rotary's frequencies are YaRN's (the 14B: factor 16 over an original 16,384,
θ 10⁹), which `nn__vector__rope_angles` does not compute — so the boot writes every position's 64 cosines and 64 sines, 512
bytes a position, into a table on the card the RoPE reads a row of (`KEY_ANGLES`; the cache is ~83 KB a position at tq8). ⭐ And past
the original 16,384 positions Mistral 3 scales its queries — Llama 4's `1 + β log(1 + ⌊pos / 16384⌋)`, β 0.1 — which
the queries' table carries in its angles (`QUERY_ANGLES`): a rotation and a scale commute, and where the scale is 1 the two
tables are the same bytes.

The cache is every layer's keys and values in halves, `[position][kv head][head dim]`, up to `max_context`.

⭐ OR THE PROGRAM STANDS IT UP (`boot` "program", v4 part 3 M2): the boot's sections come from this plan as ever — the
pools are carved at the boot until M4 — and then `lisp/mistral3_load.lisp` does what `load_weights`, `load_buffers` and
`load_names` do here: it works out the collections from the pack's records, reads the weights from the pack's files into
their slots, makes the buffers and the tables and binds every name `mistral3.lisp` reads, the angles' tables with nn's
`nn__vector__angle_rows`. This class hands it the pack (▶ program_boot.py) and the config's numbers (`program_values`),
and reads back the few names its own methods use. "python" is the boot above; "auto", the default (⚖ 2026-12-24), the
program's wherever it stands the model up (the embedding where the card reads it) and the boot above elsewhere; both boot
the same pack.
The option is temporary (⚖ 2026-12-23 *"boot=program will be removed once the lisp vm stands on its own and the model can
be initialized from python"*): it stands while the program's boot is one family's, and goes when the engine stands a model
up by its program alone and Python only starts it.
"""
import math
import os

import numpy as np

from . import program_boot, progress, sampling
from .machine import OPENCL1_FAMILIES
from .generate import GENERATE_MOST, STOPS_MOST, Generates
from .model_folder import NL, Refused
from .family_base import _half, expert_type, layer_lines, program_classes, program_element_cache, ram_buffers, rotation_signs

ARCHITECTURES = ("ministral3",)
NN_MLP_ROWS_MAX = 1024                # nn's NN__MLP__ROWS_MAX: the MLP's rows scratch starts with that many rows' pairs
CARD, CPU = 0, 1



def yarn_inv_freq(head_dim, rope):
    """The rotary's frequencies, as HF's `_compute_yarn_parameters` makes them, and the factor its cos and sin carry."""
    base, factor = float(rope["rope_theta"]), float(rope["factor"])
    orig = int(rope["original_max_position_embeddings"])
    beta_fast, beta_slow = float(rope.get("beta_fast", 32.0)), float(rope.get("beta_slow", 1.0))

    def mscale(scale, m=1.0):
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0
    ms, ms_all = rope.get("mscale"), rope.get("mscale_all_dim")
    attention = mscale(factor, ms) / mscale(factor, ms_all) if ms and ms_all else mscale(factor)
    if rope.get("attention_factor") is not None:
        attention = float(rope["attention_factor"])

    def correction(n_rot):
        return (head_dim * math.log(orig / (n_rot * 2 * math.pi))) / (2 * math.log(base))
    low, high = correction(beta_fast), correction(beta_slow)
    if rope.get("truncate", True):
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, head_dim - 1)
    if low == high:
        high += 0.001
    pos_freqs = base ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    extrapolation, interpolation = 1.0 / pos_freqs, 1.0 / (factor * pos_freqs)
    ramp = np.clip((np.arange(head_dim // 2, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
    keep = 1.0 - ramp                              # the share of a frequency that is extrapolated
    return interpolation * (1.0 - keep) + extrapolation * keep, attention


class Ministral3(Generates):
    PROGRAM = ("mistral3", "mistral3_cpu", "load_base", "mistral3_load", "sampling", "generate", "llm_base")   # the model folder's lisp/ files (▶ `ModelFolder.program`)
    SAMPLES_ON_CARD = True          # `head_sample` — ▶ `sampling`
    BINDINGS = 512                  # the names the program's environment holds

    def __init__(self, folder, machine, max_context=8192, layers=None, embed_on="auto", boot="auto"):
        if folder.architecture not in ARCHITECTURES:
            raise Refused("%s is a %r model, not one of %s" % (folder.path, folder.architecture, ARCHITECTURES))
        # `boot`: which stands the model up — this class ("python") or its program ("program"); "auto", the default, the
        #   program wherever it stands this configuration up, else this class; temporary (▶ the module's doc)
        if boot not in ("auto", "python", "program"):
            raise Refused("boot is 'auto', 'python' or 'program', not %r" % (boot,))
        self.BOOT = boot
        c, b = folder.config, folder.bundle
        self.folder, self.m, self.b = folder, machine, b
        self.H, self.LAYERS, self.INTER = c["hidden_size"], c["num_hidden_layers"], c["intermediate_size"]
        self.QH, self.KVH = c["num_attention_heads"], c["num_key_value_heads"]
        self.AH = c.get("head_dim") or self.H // self.QH
        self.QW, self.KVW = self.QH * self.AH, self.KVH * self.AH
        self.EPSILON = float(c["rms_norm_eps"])
        rope = c.get("rope_parameters") or c.get("rope_scaling") or {}
        if (rope.get("rope_type") or rope.get("type")) == "yarn":
            self.INV_FREQ, self.ROPE_SCALE = yarn_inv_freq(self.AH, rope)
            limit = int(rope["original_max_position_embeddings"])
        else:
            theta = float(rope.get("rope_theta") or c["rope_theta"])
            self.INV_FREQ, self.ROPE_SCALE = 1.0 / theta ** (np.arange(0, self.AH, 2, dtype=np.float64) / self.AH), 1.0
            limit = max_context
        # Llama 4's query scaling past the original context (1 everywhere when the config has none)
        self.Q_BETA, self.Q_SPAN = float(rope.get("llama_4_scaling_beta") or 0.0), limit
        if max_context > c.get("max_position_embeddings", max_context):
            raise Refused("max_context %d is past the model's %d" % (max_context, c["max_position_embeddings"]))
        self.max_context = int(max_context)
        # a prompt's rows a call (▶ nn's `nn__matrix__attention_layer`, `nn__matrix__mlp`): nn's 256, or the context if shorter; the
        # attention's scores hold as many of them as fit 32 MiB — a row's are query heads × the context, fp32 — and the verb
        # attends the chunk that many rows at a time
        self.CHUNK = min(256, self.max_context)
        self.SCORES_ROWS = max(self.QH * self.max_context * 4, 32 << 20)
        self.MOE = False
        # ⭐ THE EMBEDDING ON THE CPU, as Qwen's (▶ qwen3_5.py `embed_on`): a token's row decoded by the CPU worker from its
        #   own RAM and copied across, HIDDEN halves, so the table never reaches the card. Through an OpenCL 1.2 family the
        #   card's reading its row in place keeps the table twice and crosses it whole each token, both ways — the 14B's
        #   is 8-bit, 671 MB. `"auto"`: the CPU there alone.
        if embed_on not in ("auto", "card", "cpu"):
            raise Refused("embed_on is 'auto', 'card' or 'cpu', not %r" % (embed_on,))
        #   A folder whose lisp/ predates mistral3_cpu.lisp keeps the table where it was under "auto".
        self.EMBED_CPU = embed_on == "cpu" or (embed_on == "auto" and machine.silicon in OPENCL1_FAMILIES
                                               and folder.has_program("mistral3_cpu"))
        if boot == "auto":                          # ⚖ 2026-12-24 the program's boot the default where it stands the model up
            self.BOOT = boot = ("program" if not self.EMBED_CPU and folder.has_program("load_base")
                                and folder.has_program("mistral3_load") else "python")
        if boot == "program" and self.EMBED_CPU:
            raise Refused("boot 'program' keeps the embedding where the card reads it: the CPU worker's table (embed_on "
                          "'cpu', or 'auto' through an OpenCL 1.2 family) is the Python boot's still")
        if boot == "program" and not (folder.has_program("load_base") and folder.has_program("mistral3_load")):
            raise Refused("boot 'program' reads lisp/load_base.lisp and lisp/mistral3_load.lisp, which %s's program does not "
                          "have both of" % folder.path)
        self.run_layers = list(range(self.LAYERS)) if layers is None else sorted(layers)
        g = NL.read_records(folder.path, "global")
        self.global_ = g
        self.head_rec, self.emb_rec = g["lm_head.weight"], g["model.language_model.embed_tokens.weight"]
        self.VOCAB = int(self.head_rec["rows"])
        self._plan()

    # ── ① the collections: a type a shape of matrix, the head, the cache ─────────────────────────────────────────
    def _plan(self):
        b, run = self.b, self.run_layers
        names = sorted({n for l in run for n in b.names(l)})
        first = {n: next(l for l in run if n in b.names(l)) for n in names}
        plans = {n: NL.dense_plan(b, n, first[n]) for n in names}
        # one collection a shape, a slot a tensor of it in each layer — the norms share one, k and v another
        groups = {}
        for n in names:
            groups.setdefault((plans[n].up_data, plans[n].down_lut), []).append(n)
        self.TYPE, self.WHICH, self.PLAN, self.WIDTH = {}, {}, {}, {}
        for t, members in enumerate(groups.values()):
            for i, n in enumerate(members):
                self.TYPE[n], self.WHICH[n], self.PLAN[n] = t, i, plans[n]
            self.WIDTH[t] = len(members)
        t = len(groups)
        # ⭐ THE EMBEDDING STAYS IN RAM, a table the card reads a row of in place; the card keeps the head
        self.T_HEAD, self.T_KV = t, t + 1

        def plan_of(rec):
            data = np.asarray(rec["vbr_data"]).tobytes()
            lut = np.asarray(rec["vbr_lut"]).astype("<f2").tobytes()
            return data, lut, NL.SlotPlan(len(data), 0, 0, len(lut))
        self.head_data, self.head_lut, self.HPLAN = plan_of(self.head_rec)
        self.emb_data, self.emb_lut, self.BPLAN = plan_of(self.emb_rec)
        # what the program reads of the two tables once the engine holds them and this program does not
        self.EMB_ROW_BYTES, self.EMB_BITS = int(self.emb_rec["row_bytes"]), int(self.emb_rec["d"])
        self.EMB_DATA_BYTES, self.HEAD_BITS = len(self.emb_data), int(self.head_rec["d"])
        self.TABLE_BYTES = (len(self.emb_data) + len(self.emb_lut) + 255) // 256 * 256      # the rows, then the scales
        # the cache, a slot a layer: its keys in the up half, its values in the down — each a tq8 matrix of a row a position
        # and key-value head (row `position · KV_HEADS + head`, the HEAD_DIM codes of a tq8 row), its codes then its rows'
        # scales, each row turned as nn turns a row of HEAD_DIM (⚖ 2026-12-08 NN-262: *"all of the kv cache should be in
        # tq8"*) — the rows nn's attention over TurboQuant rows reads (`nn__vector__attention_residual_tq`)
        if self.AH % 2:
            raise Refused("a head of %d: a tq8 row is whole containers of two" % self.AH)
        self.KV_ROWS = self.max_context * self.KVH
        self.STATE_LAYOUT = 2                      # a conversation's state these rows (▶ session.py's `adopt`): 1.x's halves 1
        kv = self.KV_ROWS * (self.AH + 2)
        self.KVPLAN = NL.SlotPlan(kv, 0, 0, kv)
        plan_of_type = {self.TYPE[n]: self.PLAN[n] for n in names}
        slots = {tt: len(run) * self.WIDTH[tt] for tt in self.WIDTH}
        self.collections = ([(tt, plan_of_type[tt], slots[tt]) for tt in sorted(self.WIDTH)]
                            + [(self.T_HEAD, self.HPLAN, 1), (self.T_KV, self.KVPLAN, len(run))])
        self.arena = sum(p.slot_bytes * n for _, p, n in self.collections)

    def device_params(self):
        """The boot's device section: the buffer pools, the arena and every collection's shape."""
        # the largest class holds a prompt's three large buffers too — the MLP's and the attention's scratch, the scores
        T = self.CHUNK
        self.MLP_SCRATCH = max(2 * (2 * self.H + 4 * self.INTER), 8 * NN_MLP_ROWS_MAX + 2 * T * (3 * self.H + 4 * self.INTER))
        # the attention's: its rows' pairs, then their halves — and over the tq8 cache the chunk's values, its queries, keys
        # and values turned, its answers turned, and two residuals a row and query head (▶ nn's `nn__matrix__attention_layer`)
        self.ATT_SCRATCH = (16 * 256 + 2 * T * (3 * self.H + 3 * self.QW + self.KVW)
                            + 2 * T * (3 * self.KVW + 2 * self.QW) + 2 * 4 * T * self.QH * (self.AH + 2))
        big = max(8 << 20, self.QH * self.max_context * 4, self.VOCAB * 2, self.MLP_SCRATCH, self.ATT_SCRATCH, self.SCORES_ROWS)
        types = "".join(expert_type(t, p.up_bytes, p.down_bytes, n) for t, p, n in self.collections)
        card = ("nn__buffer_resid__size_bytes:2097152\nnn__buffer_resid__qty:8\n"
                "nn__buffer_main__size_bytes:4194304\nnn__buffer_main__qty:4\n"
                "nn__buffer_attn_out__size_bytes:1048576\nnn__buffer_attn_out__qty:64\n"
                "nn__buffer_logits__size_bytes:%d\nnn__buffer_logits__qty:7\n"
                "nn__buffer_partials__size_bytes:1048576\nnn__buffer_partials__qty:8\n"
                "nn__expert_cache_l1__size_mb:%d\n"
                % (big, (self.arena + (256 << 20)) >> 20)
                + layer_lines(self.LAYERS, 0, "f" * self.LAYERS)
                + "nn__expert__types:%d\n%s" % (len(self.collections), types)
                + ram_buffers(256 if self.EMBED_CPU else self.TABLE_BYTES))
        if self.BOOT == "program":                  # the program makes the classes and the element cache over regions
            card, self.PROGRAM_CLASSES = program_classes(card)              # (▶ `program_values`)
            card, self.PROGRAM_CACHE, self.PROGRAM_COLLECTIONS = program_element_cache(card)
        if not self.EMBED_CPU:
            return card
        # the CPU worker's section, the embedding's alone: its table, a token's row and a chunk's, and a collection of one
        # small slot, which nn asks of every section
        cpu = ("nn__buffer_resid__size_bytes:2097152\nnn__buffer_resid__qty:8\n"
               "nn__buffer_main__size_bytes:4194304\nnn__buffer_main__qty:1\n"
               "nn__buffer_attn_out__size_bytes:1048576\nnn__buffer_attn_out__qty:16\n"
               "nn__buffer_logits__size_bytes:%d\nnn__buffer_logits__qty:5\n"
               "nn__buffer_partials__size_bytes:1048576\nnn__buffer_partials__qty:8\n"
               "nn__expert_cache_l1__size_mb:256\n"
               % max(1 << 20, self.CHUNK * self.H * 2)
               + layer_lines(self.LAYERS, 0, "f" * self.LAYERS)
               + "nn__expert__types:1\n" + expert_type(0, 4096, 4096, 1)
               + ram_buffers(self.TABLE_BYTES))
        return {CARD: card, CPU: cpu}

    def workers(self):
        return [(self.m.silicon, 0)] + ([(self.m.cpu, 0)] if self.EMBED_CPU else [])

    # ── ② the load: the init script's steps (▶ entry.py `init`) ─────────────────────────────────────────────────
    def load(self, progress=None):
        """Everything after the boot, the init script's steps in its order — what `open_model` runs."""
        self.load_weights(progress)
        self.load_buffers(progress)
        self.load_names()
        self.m.define_programs(self._procedures)
        self.load_after_program()

    def load_by_card(self, progress=None):
        """A model on several cards loaded a card at a time: never here, one card holds it — False, the steps run once."""
        return False

    def load_weights(self, progress=None):
        """The head into its slot and the embedding into its RAM buffer, then each layer's matrices into their collections
        and a slot of the cache reserved for it — or, booted by the program, the pack handed to it (▶ `_program_start`)."""
        if self.BOOT == "program":
            return self._program_start()
        m, b = self.m, self.b
        loader = m.loader()
        self._head_and_embedding(loader)
        self.kv_at = {}
        for i, l in enumerate(self.run_layers):
            for t in sorted({self.TYPE[n] for n in b.names(l)}):
                loader.layer_width(l, t, self.WIDTH[t])
            for n in b.names(l):
                loader.load_dense(b, self.PLAN[n], self.TYPE[n], n, l, which=self.WHICH[n])
            loader.layer_width(l, self.T_KV, 1)
            self.kv_at[l] = loader.reserve(self.T_KV)
            loader.assign(l, self.T_KV, 0, self.kv_at[l])
            if progress:
                progress(i + 1, len(self.run_layers))
        if loader.handed() != 0:
            raise Refused("%d slots were reserved and never published" % loader.handed())

    def _head_and_embedding(self, loader):
        """The head into its slot and the embedding into its RAM buffer, before any layer — then the program lets go of
        its own copies of them: global.pkl's two records and the bytes made of them. The layers then load beside the
        engine's copy alone, so the load holds one tensor at a time above the model, not the two tables.
        ⛳ THE HEAD HAS A COLLECTION OF ITS OWN AND THE EMBEDDING IS THE ONE RAM BUFFER, so neither comes first at another
          slot's or buffer's expense: every address is what it was with the tables loaded last.
        `MEASURED` (▶ measurements/2026-10-13_cpu_without_avx2.md): every slot and buffer at its offset on the 14B, the 27B,
        the 35B and GLM; the 14B through x86_avx2 holds 7.36 GB after its load, against 9.98, and peaks at 7.38, against 10.58."""
        m = self.m
        loader.layer_width(0, self.T_HEAD, 1)
        loader.load_bytes(self.HPLAN, self.T_HEAD, 0, self.head_data, self.head_lut)
        if self.EMBED_CPU:                          # the CPU worker's own (▶ `__init__`), with a token's row and a chunk's
            m.act_as(CPU)
        table = "cpu_embedding" if self.EMBED_CPU else "EMBEDDING"
        self.EMB_AT = m.buffer(self.TABLE_BYTES, table + "_planes", ram=True)
        m.write(self.EMB_AT, self.emb_data)
        m.write(self.EMB_AT + self.EMB_DATA_BYTES, self.emb_lut)
        # the table as the matrix a program reads a row of: its codes, then one scale a row
        m.matrix_turboquant(table, table + "_planes", self.EMB_DATA_BYTES // 2, self.EMB_DATA_BYTES // 2, self.VOCAB, self.H, self.EMB_BITS)
        if self.EMBED_CPU:
            # tqfp16, the rows as the codec left them: nn's conversion into fp16 would turn them back too, and the program
            # turns them back itself (▶ lisp/mistral3.lisp's `embed_into`)
            m.vector(self.H, "tqfp16", "cpu_embedding_row")
            m.vector(self.CHUNK * self.H, "tqfp16", "cpu_embedding_rows")
            m.act_as(CARD)
        for name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
            del self.global_[name]
        self.head_rec = self.emb_rec = None
        self.head_data = self.head_lut = self.emb_data = self.emb_lut = None

    def load_buffers(self, progress=None):
        """The scratch, the angles' tables, the answer's buffers (▶ `_buffers`) — the program's own, booted by it."""
        if self.BOOT == "python":
            self._buffers()

    def load_names(self):
        """The names lisp/mistral3.lisp is written against (▶ `_bindings`) — or, booted by the program, its `(load)` run."""
        if self.BOOT == "program":
            return self._program_load()
        self._bindings()

    # ── ②b the program's boot (`boot` "program"): the start, the config's numbers, its (load) ───────────────────────
    def program_values(self):
        """The config's numbers and the plan's sizes the load program reads (▶ lisp/mistral3_load.lisp's header): the
        shape, the scratch the pools were carved for, YaRN's frequencies and the queries' scale a span, and the runtime's."""
        spans = -(-self.max_context // self.Q_SPAN)
        return dict(CHUNK=self.CHUNK, KV_ROWS=self.KV_ROWS, RUN=len(self.run_layers),
                    PLAN_MLP_SCRATCH=self.MLP_SCRATCH, PLAN_ATTENTION_SCRATCH=self.ATT_SCRATCH,
                    PLAN_SCORES_ROWS=self.SCORES_ROWS, PLAN_TABLE_BYTES=self.TABLE_BYTES, MLP_ROWS_MOST=NN_MLP_ROWS_MAX,
                    ROPE_SCALE=float(self.ROPE_SCALE), QUERY_SPAN=self.Q_SPAN,
                    STOPS=STOPS_MOST, SEEN=sampling.SEEN, GENERATE_MOST=GENERATE_MOST, K_MOST=sampling.K_MOST,
                    EMBED_ON_CPU=False, CARD=CARD, CPU=CPU, SLOT_ALIGNMENT=4096, CARD_DEVICE=self.m.device_of(CARD),
                    ON_PROCESSOR=self.m.on_processor(CARD), **self.PROGRAM_CACHE), \
            dict(RUN_LAYERS=list(self.run_layers), FREQUENCIES=[repr(float(f)) for f in self.INV_FREQ],
                 QUERY_SCALES=[repr(float(self.query_scale(k * self.Q_SPAN))) for k in range(spans)],
                 **self.PROGRAM_CLASSES, **self.PROGRAM_COLLECTIONS)

    def _program_start(self):
        """The pack handed to the program (▶ program_boot.py), and the config's numbers bound; the global records' arrays
        let go — the program reads the bytes from the pack's files itself."""
        values, arrays = self.program_values()
        self.m.bind_values(values)
        for name, items in arrays.items():
            self.m.array(name, items)
        program_boot.start(self.m, self.folder.path, self.b, self.run_layers, self.global_,
                           dict(max_context=self.max_context, expert_slices=1))
        self.global_ = self.head_rec = self.emb_rec = None
        self.head_data = self.head_lut = self.emb_data = self.emb_lut = None

    def _program_load(self):
        """lisp/load_base.lisp and lisp/mistral3_load.lisp read and its `(load)` run — before mistral3.lisp is read, whose top-level `if`s read
        the names it binds — then its entry let go, so the init script's own call finds none; the names this class's
        methods read taken back: whether a prompt runs as rows, the logits' address, each layer's cache slot."""
        m = self.m
        m.load_source(self.folder.program("load_base"))
        m.load_source(self.folder.program("mistral3_load"))
        m.call_load()
        m.must("(begin (sys__closure_bindings__remove 0 'load) 0)", "the load's entry let go")
        program_boot.agrees(m, dict(HIDDEN=self.H, INTERMEDIATE=self.INTER, EPSILON=self.EPSILON, VOCAB=self.VOCAB,
                                    Q_HEADS=self.QH, KV_HEADS=self.KVH, HEAD_DIM=self.AH, Q_WIDTH=self.QW,
                                    KV_WIDTH=self.KVW, HIDDEN_BYTES=2 * self.H, MAX_CONTEXT=self.max_context,
                                    ELEMENT_CACHE_SLICES=1))
        self.ROWS = m.run("(begin ROWS)")[0] == m.K["sys__value_true"]
        kind, ref = m.run("(begin logits_h)")
        if kind != m.K["sys__object_reference"]:
            raise Refused("the program's load bound no logits_h")
        self.LOGITS_AT = m.e.sys.peek(m.e.sys.full_address(ref))[2][0]
        m.e.release(ref)
        self.kv_at = {}                              # each layer's cache slot, read from the view the program keeps of it
        for i, l in enumerate(self.run_layers):
            kind, ref = m.run("(nth KV_SLOTS %d)" % i)
            if kind != m.K["sys__object_reference"]:
                raise Refused("the program's load kept no cache slot for layer %d" % l)
            self.kv_at[l] = m.e.sys.peek(m.e.sys.full_address(ref))[2][0]
            m.e.release(ref)
        self._stops = None                          # `generate`'s end tokens, none set yet (▶ generate.py)

    def load_after_program(self):
        """What reads the program once it stands: nothing for this family — no seats, no tier."""

    def _buffers(self):
        m, H = self.m, self.H
        signs = rotation_signs(self.global_)
        final_w = np.frombuffer(np.asarray(self.global_["model.language_model.norm.weight"]["vbr_data"]).tobytes(),
                                dtype="<f2").astype(np.float64)[:H]
        m.buffer(1024, "signs", _half(signs[:512]))
        m.vector(512, "fp16", "nn__rotation__signs", _half(signs[:512]))   # what nn's tqfp16 conversions read (▶ nn's init.lisp)
        m.buffer(1024, "ones", _half(np.ones(512)))
        m.vector(H, "fp16", "signs_across_hidden", _half(np.tile(signs[:512], H // 512)))
        m.vector(H, "fp16", "final_norm", _half(final_w))       # Mistral's norm is a plain gain
        m.vector(H, "fp16", "zeros", _half(np.zeros(H)))
        m.buffer(64, "one", _half(np.ones(32)))                 # the MLP's down's one weight (▶ nn's mlp.cuh)
        T = self.CHUNK
        # the MLP's scratch, a position's or a chunk's: the rows' pairs, then h · hrot · [gates · ups] · act · actr · ao
        m.buffer(self.MLP_SCRATCH, "mlp_scratch")
        # a chunk's: its rows in and out, the attention's scratch — two lists of pairs, then
        # h · hrot · [q · k] · att · attr · ao (▶ nn's attention.cuh) — its scores, its tokens
        m.vector(T * H, "fp16", "residual_rows")
        m.vector(T * H, "fp16", "residual_attended_rows")
        m.buffer(self.ATT_SCRATCH, "att_scratch")
        m.buffer(self.SCORES_ROWS, "scores_rows")
        m.node_array("PROMPT", T)
        self.X_AT = m.vector(H, "fp16", "residual")
        for nm, n in (("residual_attended", H), ("embedding_row", H), ("embedding_hadamard", H), ("normed", H),
                      ("normed_rotated", H), ("projected", H), ("final_normed", H), ("final_normed_rotated", H),
                      ("queries", self.QW), ("keys", self.KVW), ("values", self.KVW), ("answers", self.QW),
                      ("answers_rotated", self.QW), ("queries_turned", self.QW), ("answers_turned", self.QW),
                      ("gate", self.INTER), ("up", self.INTER), ("activation_rotated", self.INTER)):
            turned = nm in ("embedding_row", "queries_turned", "answers_turned")
            m.vector(n, "tqfp16" if turned else "fp16", nm)        # each a vector of its length, which nn's vector verbs
            #   read; embedding_row the embedding's row decoded and still turned, which the program turns back (▶
            #   cpu_embedding_row above); the queries turned a head at a time, and the heads' answers as they come, turned
        # ⭐ THE ATTENTION OVER THE CACHE'S tq8 ROWS (NN-262): every query head's scores over the context, fp32, and the
        #   residual each head's mix gathers in before it is finished
        m.buffer(self.QH * self.max_context * 4, "attention_scores")
        m.buffer(self.QH * (self.AH + 2) * 4, "attention_residual")
        # the matrices over them: a position's keys and values a head a row, as they go into the cache; the queries a head
        #   a row, and turned; the heads' mixes turned, and turned back
        for name, text in (("keys_by_head", "(nn__matrix__create_fp16 keys %d %d)" % (self.KVH, self.AH)),
                           ("values_by_head", "(nn__matrix__create_fp16 values %d %d)" % (self.KVH, self.AH)),
                           ("queries_by_head", "(nn__matrix__create_fp16 queries %d %d)" % (self.QH, self.AH)),
                           ("queries_by_head_turned", "(nn__matrix__create_tqfp16 queries_turned %d %d)" % (self.QH, self.AH)),
                           ("answers_by_head_turned", "(nn__matrix__create_tqfp16 answers_turned %d %d)" % (self.QH, self.AH)),
                           ("answers_by_head", "(nn__matrix__create_fp16 answers %d %d)" % (self.QH, self.AH))):
            m.must("(sys__closure_bindings__add %d '%s %s)" % (m.env, name, text), "the matrix %r" % name, "sys__value_true")
        # every position's cosines then sines, fp32, a row each: the keys', and the queries' with their scale in them
        keys, queries = [], []
        for pos in range(self.max_context):
            ang = pos * self.INV_FREQ
            cs = np.concatenate([np.cos(ang), np.sin(ang)]) * self.ROPE_SCALE
            keys.append(cs.astype("<f4").tobytes())
            queries.append((cs * self.query_scale(pos)).astype("<f4").tobytes())
        m.buffer(self.max_context * self.AH * 4, "KEY_ANGLES", b"".join(keys))
        m.buffer(self.max_context * self.AH * 4, "QUERY_ANGLES", b"".join(queries))
        self._answer_buffers()                      # what `generate` made, the end tokens it watches for
        self.LOGITS_AT = m.vector(self.VOCAB, "fp16", "logits_h")
        m.buffer(64, "res")
        sampling.buffers(m)
        self.global_ = None                         # what was left of global.pkl, read by the buffers

    # ── ③ the names the program is written against, and the program ──────────────────────────────────────────
    def plane(self, l, n, which):
        p = self.PLAN[n]
        at, size = (p.at_up_data, p.up_data) if which == "data" else (p.at_down_lut, p.down_lut)
        return "(nn__element_cache__view %d %d %d %d %d)" % (l, self.TYPE[n], self.WHICH[n], at, size)

    MATRICES = (("Q", "self_attn.q_proj.weight"), ("K", "self_attn.k_proj.weight"), ("V", "self_attn.v_proj.weight"),
                ("O", "self_attn.o_proj.weight"), ("GATE", "mlp.gate_proj.weight"), ("UP", "mlp.up_proj.weight"),
                ("DOWN", "mlp.down_proj.weight"))

    def _bindings(self):
        """What `lisp/mistral3.lisp` reads: the shape, each matrix's width, and a layer's planes gathered into arrays
        indexed by its place in the layers this machine runs."""
        m, H, run, b = self.m, self.H, self.run_layers, self.b
        head = lambda at, size: "(nn__element_cache__view 0 %d 0 %d %d)" % (self.T_HEAD, at, size)
        values = dict(HIDDEN=H, INTERMEDIATE=self.INTER, EPSILON=self.EPSILON, VOCAB=self.VOCAB, RUN=len(run), Q_HEADS=self.QH,
                      KV_HEADS=self.KVH, HEAD_DIM=self.AH, Q_WIDTH=self.QW, KV_WIDTH=self.KVW,
                      ANGLES_ROW_HALVES=self.AH * 2, STOPS=STOPS_MOST, SEEN=sampling.SEEN,
                      HEAD_CODES=head(self.HPLAN.at_up_data, self.HPLAN.up_data),
                      HEAD_SCALES=head(self.HPLAN.at_down_lut, self.HPLAN.down_lut), HEAD_BITS=self.HEAD_BITS,
                      KV_TYPE=self.T_KV, KEYS_AT=self.KVPLAN.at_up_data, VALUES_AT=self.KVPLAN.at_down_data,
                      KV_SCALES_AT=self.KV_ROWS * self.AH,
                      EMBED_ON_CPU=bool(self.EMBED_CPU), CARD=CARD, CPU=CPU, HIDDEN_BYTES=2 * H)
        for short, n in self.MATRICES:
            bits = {int(b.record(l, n).d) for l in run}
            if len(bits) != 1:
                raise Refused("%s is packed at %s bits across the layers; the program takes one width" % (n, sorted(bits)))
            values[short + "_BITS"] = bits.pop()
        values["MLP_WORDS"] = 16 in (values["GATE_BITS"], values["UP_BITS"], values["DOWN_BITS"])
        m.bind_values(values)
        if self.EMBED_CPU:
            m.node_array("EMBEDDING_TOKENS", 2)  # the token whose row the CPU decodes, and a prompt chunk's count
        m.array("LAYER", list(run))
        # a layer's gains as fp16 vectors of the hidden width, the rmsnorm's weight (▶ nn's `nn__vector__rmsnorm`)
        gain = lambda l, n: "(nn__vector__view %s 0 %d nn__vector__datatype__fp16)" % (self.plane(l, n, "data"), H)
        m.array("INPUT_NORM", [gain(l, "input_layernorm.weight") for l in run])
        m.array("POST_NORM", [gain(l, "post_attention_layernorm.weight") for l in run])
        for short, n in self.MATRICES:
            m.array(short + "_CODES", [self.plane(l, n, "data") for l in run])
            m.array(short + "_SCALES", [self.plane(l, n, "lut") for l in run])
        # each layer's MLP as nn's table (▶ nn's `contracts/objects/mlp.cuh`)
        ms = [n for short, n in self.MATRICES if short in ("GATE", "UP", "DOWN")]
        for l in run:
            m.table("ml%d" % l, [self.plane(l, "post_attention_layernorm.weight", "data")]
                    + [c for n in ms for c in (self.plane(l, n, "data"), self.plane(l, n, "lut"))]
                    + ["signs", "one", "mlp_scratch", H, self.INTER] + [values[s + "_BITS"] for s in ("GATE", "UP", "DOWN")]
                    + [self.EPSILON])
        m.array("MLP", ["ml%d" % l for l in run])
        # ⭐ A PROMPT AS ROWS: each layer's attention as nn's table (▶ nn's `contracts/objects/attention.cuh`), where every
        # matrix is TurboQuant's and the widths are whole blocks of 512; otherwise a prompt is read a position at a time. The
        # cache's tq8 rows a cell for their codes and one for their scales, the cache's width 8 (NN-262)
        self.ROWS = (16 not in [values[s + "_BITS"] for s, _ in self.MATRICES] and H % 512 == 0 and self.QW % 512 == 0)
        if self.ROWS:
            codes = lambda l, at: "(nn__element_cache__view %d %d 0 %d %d)" % (l, self.T_KV, at, self.KV_ROWS * self.AH)
            scales = lambda l, at: ("(nn__element_cache__view %d %d 0 %d %d)"
                                    % (l, self.T_KV, at + self.KV_ROWS * self.AH, self.KV_ROWS * 2))
            ats = [n for short, n in self.MATRICES if short in ("Q", "K", "V", "O")]
            for l in run:
                m.table("at%d" % l, [self.plane(l, "input_layernorm.weight", "data")]
                        + [c for n in ats for c in (self.plane(l, n, "data"), self.plane(l, n, "lut"))]
                        + [codes(l, self.KVPLAN.at_up_data), codes(l, self.KVPLAN.at_down_data), "QUERY_ANGLES", "KEY_ANGLES", "signs",
                           "att_scratch", "scores_rows", scales(l, self.KVPLAN.at_up_data), scales(l, self.KVPLAN.at_down_data),
                           H, self.QH, self.KVH, self.AH]
                        + [values[s + "_BITS"] for s in ("Q", "K", "V", "O")] + [8, self.EPSILON])
            m.array("ATTENTION", ["at%d" % l for l in run])

    def _procedures(self):
        """The program: `lisp/mistral3.lisp`, the sampler's and `generate` — and, the embedding on the CPU, its closure forms."""
        self.m.load_source(self.folder.program("mistral3"))
        self.m.load_source(self.folder.program("llm_base"))     # a token's and a chunk's run, over this file's hooks
        self.m.load_source(self.folder.program("sampling"))
        self.m.load_source(self.folder.program("generate"))
        if self.EMBED_CPU:
            self.m.load_source(self.folder.program("mistral3_cpu"))

    # ── ④ running ─────────────────────────────────────────────────────────────────────────────────────────────
    def reset(self):
        """A conversation from nothing: the cache needs nothing — a position reads only rows it has written."""

    def query_scale(self, pos):
        """Llama 4's factor on the queries at `pos`: 1 within the original context, then a step every `span` positions."""
        return 1.0 + self.Q_BETA * math.log(1.0 + math.floor(pos / self.Q_SPAN))

    def step(self, token, pos, greedy=True, sample=None, head=None):
        """One position: the token in, the next token out — greedy, or drawn on the card by `sample` (a `sampling.head`)
        — or the logits left for a sampler on the host (answers None). `head` replaces all three."""
        if pos >= self.max_context:
            raise Refused("position %d is past the context of %d" % (pos, self.max_context))
        head = head or sample or ("(head)" if greedy else "(head_logits)")
        got = self._run("(begin (position %d %d) %s)" % (token, pos, head), "position %d" % pos)
        return got if greedy or sample else None

    def _run(self, text, what):
        """A program's answer. ⛳ With the embedding on the CPU it runs with every worker standing — it hands the CPU's work
        (`sys__scheduler__add`) — and a program that does not would find the CPU's worker never started."""
        if self.EMBED_CPU:
            return self.m.grid(text)[1]
        return self.m.must(text, what)

    def _prompt(self, tokens):
        """A prompt chunk's tokens into PROMPT, which `embed_rows` reads — sixty-four to a program, as a program is one
        form and a form must fit one of the heap's chunks."""
        for at in range(0, len(tokens), 64):
            self.m.must("(begin %s 0)" % " ".join("(sys__node_array__set PROMPT %d %d)" % (i, t)
                                                  for i, t in enumerate(tokens[at:at + 64], at)), "the prompt's tokens")

    def prefill(self, tokens, first, greedy=True, sample=None):
        """Positions `first ..` for `tokens` in chunks of rows — each layer one call a chunk — then the next token from
        the last row (greedy, or drawn by `sample`), or its logits left; a position at a time where the pack keeps a
        layer's matrix in halves, the head only at the last, the others' logits never made."""
        if first + len(tokens) > self.max_context:
            raise Refused("positions to %d are past the context of %d" % (first + len(tokens), self.max_context))
        if not self.ROWS:
            for i, t in enumerate(tokens[:-1]):
                self.step(t, first + i, head="(type residual)")
            return self.step(tokens[-1], first + len(tokens) - 1, greedy, sample)
        for at in range(0, len(tokens), self.CHUNK):
            chunk = tokens[at:at + self.CHUNK]
            self._prompt(chunk)
            self._run("(begin (embed_rows %d) (rows %d %d) (type residual_rows))" % (len(chunk), first + at, len(chunk)),
                      "the rows from %d" % (first + at))
            progress.read(at + len(chunk))
            last = len(chunk) - 1
        head = sample or ("(head)" if greedy else "(head_logits)")
        got = self.m.must("(begin (nn__vector__add (nn__vector__view residual_rows %d %d) zeros residual) %s)"
                          % (last * self.H, self.H, head), "the prompt's last row")
        return got if greedy or sample else None

    def logits(self):
        return np.frombuffer(self.m.read(self.LOGITS_AT, self.VOCAB * 2), dtype="<f2").astype(np.float32)

    # ── LoRAs: none yet for this family ─────────────────────────────────────────────────────────────────────
    active_lora = None

    def load_lora(self, name):
        if name is not None:
            raise Refused("Ministral 3 has no LoRA overlays in this runtime yet")
        return 0.0

    def unload_lora(self):
        pass

    def lora_identity(self):
        return None

    def state_regions(self, length, where=None):
        """(address, bytes) of everything a conversation of `length` positions has written: each layer's keys and values.
        `where`: each layer's address — the load's by default; a table of zeros answers the sizes before the boot."""
        p, kv = self.KVPLAN, self.kv_at if where is None else where
        codes, scales = length * self.KVW, length * self.KVH * 2  # the rows of positions `0 .. length`: codes, scales
        return [(kv[l] + half + at, n) for l in self.run_layers for half in (p.at_up_data, p.at_down_data)
                for at, n in ((0, codes), (self.KV_ROWS * self.AH, scales))]
