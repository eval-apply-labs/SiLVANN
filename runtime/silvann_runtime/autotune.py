"""THE SETUP A MODEL BOOTS WITH, CHOSEN FOR THE MACHINE IT BOOTS ON — the options a config leaves out (NN-83).

A model's speed turns on where its parts sit: its experts on the card or on the CPU, read from RAM or from the disk, how
much of the card holds the experts used most (a tier), how long a conversation the card's cache is sized for. `choose`
picks them by trying them on the card and measuring the RAM:

  the card     its pool is allocated when the machine boots, so a boot it cannot hold is refused at once — `MEASURED`
               2026-10-14 on an RTX 5060 Ti (measurements/2026-10-14_nn83_autotune.md): a refusal in about 1.5 s, and the
               same process boots again after it; on an MI50 (gfx906) in 2.3-2.7 s
               (measurements/2026-10-14_v080rc1_on_node03.md). Candidates are tried fastest first.
  the RAM      never tried: an allocation the system grants and cannot back ends in the OOM killer. The experts go to RAM
               when they, the process's own memory beside them and 500 MB to spare fit in what this process may hold
               (`experts_file.in_ram`; `experts_file.limit`: its cgroup's limit — a container's, a capped scope's — else
               what the system has available), else they are read from the disk.

  ① a dense model on the card; a MoE model's experts on the card where it boots with them beside the whole context
  ② else on the CPU, in RAM where they fit, the card a tier of them kept in RAM too: the largest the card boots with
     beside the context, in steps of STEP_GB
  ③ else read from the disk into a cache in RAM, the card a tier fed from that cache one way — RAM holds what the card
     does not — and GLM's prompt DISK_CHUNK positions at a time (`MEASURED` 2026-10-14, held to 28 GB on the RTX 5060
     Ti: 10.6 positions/s against 8.3 at 256, the answer the same)
  ④ the context as long as the card holds beside the model, up to the number asked (or the model's length, "max"),
     down to MIN_CONTEXT — the tier only once the context is whole (⚖ 2026-11-09)
  every trial with the config's `vram_margin_mb` (VRAM_MARGIN_MB by default) of each card held beside it (`_held`), so
  what is chosen leaves that much free for whatever else draws on the card

The context comes first: the conversation's cache for the whole context is the card's before any tier (a tier a little
smaller costs a little speed; a cache too small refuses a conversation). The context grows to what the card holds
beside the model, up to the number the config's `max_context` names — or, `"max"` (⚖ 2026-10-14), up to the model's own
length (`model_length`) — and a tier only once the context is whole (⚖ 2026-11-09, for a number too). A MoE model's
experts are the card's where it holds them beside that whole context, else the CPU's — in RAM where they fit, else read
from the disk (⚖ 2026-11-26) — and the tier is lent the cache's rows a conversation has not reached (▶ qwen3_5's and glm5's `_lend`), so
the context costs the tier only what a conversation uses of it. Where the whole length does not fit beside the model,
a tier so lent is kept at the least the model takes — a slot a layer — and the context takes the rest of the card
(⚖ 2026-10-17: *"you set up the max tokens against the available space … it sizes the l1 cache against the actual
tokens on the moe setups"*).

The choice is kept in the model folder (`autotune.json`) under what it was made for — the card (its family, and its name
and memory where its vendor's tool says them), the machine's RAM (its cgroup's limit where there is one), the context and the config's options,
and the release (`_release`: an update chooses again) —
and the next boot on the same takes it without trying; a boot the card refuses all the same chooses again (`fresh`).

A config's options win: what it names of the placement (`experts_from` — the runtime's `experts_on` with it — and `card_experts_gb`) is kept and the
rest chosen around it — `"auto"` names nothing, so `{"experts_from": "ram"}` keeps the experts on the CPU, in RAM, and chooses
the tier — and its other options are kept in every candidate; a placement it names in full is booted as it is. A machine with no card is not tried — its "card" is the CPU's memory — nor an
integrated GPU before Gen9 (`intel_opencl1_igpu`), whose memory is the PC's RAM — where pictures are read on the CPU unless the
config's `picture_pixels` gives them room.
"""
import collections
import datetime
import glob
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import time

from . import expert_tier, experts_file
from .machine import CPU_FAMILIES, HEAP_MB, OPENCL1_FAMILIES, OPENCL_FAMILIES, Machine, own_memory
from .model_folder import ModelFolder, NoRoom, Refused, retired_options
from .system import LIBRARY_SUFFIX, card_budgets, cards_held, memory, past_the_card, spilled
from .vision import video_ram

PLACEMENT = ("experts_on", "experts_from", "card_experts_gb")
STEP_GB = 0.25           # ⚖ 2026-10-14 "128/256mb is good": the tier's step
VRAM_MARGIN_MB = 50      # what each card keeps free unless the config's `vram_margin_mb` says — ⚖ 2026-10-17 "we should
                         # have a vram_margin_mb parameter instead that tells us how many mb to leave available on the gpu
                         # when booting a model, so that it can be configured rather than taken at 256 even for system that
                         # run headless" · "set it as default at 50mb of margin, it should be more than enough". Held by
                         # every trial boot (`_held`), so whatever is chosen leaves it free
POOL = re.compile(r"nn__expert_cache_l1__size_mb:(\d+)")
CTX_STEP = 1024          # the context's step, where it takes what the card holds (`"max"`)
MIN_CONTEXT = 4096
NO_CARD_CONTEXT = 32768  # `"max"` on a machine with no card of its own, and a model that names no length
NOT_A_CARD = CPU_FAMILIES + ("host", "intel_opencl1_igpu")   # silicon whose pool is the PC's RAM: never tried — but a
                         # device of it whose memory is its own is a card (`machine.own_memory`), and is tried as one;
                         # an NVIDIA card through OpenCL 1.2 (`nvidia_opencl1`, NN-96) is a card
TIER_MAX_GB = 128        # the binary search's ceiling, past any card's memory
DISK_CHUNK = 1024        # GLM's prompt rows a step with its experts on the disk (Qwen's chunk is its own option)
# ⭐ A PROMPT'S EXPERTS STREAMED ONTO THE CARD A SLICE OF ROWS AT A TIME (NN-115, NN-225; ⚖ 2026-11-28 *"the point is to
#   notify node03 once you get the rates then make this the auto default"* · *"i do think that 4096 is going to be the sweet
#   spot, for half a gb of vram you almost double the prefill rate"*): where the model takes `stream` and the card holds a
#   tier, the tier and the context are sized with the ring and the slice beside them. `MEASURED` the precision, GLM D8E4
#   from the disk at 62G (measurements/2026-11-28_glm_stream_precision.md): 20k at 62.4 positions/s with 2,048 rows, 101.5
#   with 4,096 (the tier 2.0 GB), 172.3 with 10,240 — the CPU's path 11–14
STREAM_ROWS = 4096
# ⭐ A SLICE BY MODEL TYPE, for a model whose class its pack's loader defines (▶ model_loader.py — a constant there would
#   change the loader's bytes, which every person who runs it is asked about again): ERNIE 5.5 16384 (⚖ 2026-12-25 the user:
#   *"ernie 16384"*). `MEASURED` the precision's 5060 Ti, ERNIE 5.5 Flash 20k cold under 32G, experts from the disk: 4096
#   132.4 · 8192 167.8 · 16384 187.4 positions/s, the context 504,832 · 385,024 · 120,832
STREAM_ROWS_OF = {"ernie5_5_moe": 16384}
# ⭐ A SLICE LARGER THAN STREAM_ROWS LEAVES THE CONTEXT A LONG CONVERSATION, OR IT IS HALVED (⚖ 2026-12-26 the user: *"do
#   the fix"*): the larger slice's buffers take the card's memory from the context, so a model's own slice is taken only
#   while the context beside it holds SLICE_CONTEXT positions (or the length asked, where that is less), and halved toward
#   STREAM_ROWS until it does. `MEASURED` the precision's 5060 Ti, Qwen 4 35B-A3B under 8G from the disk, 7,680 MiB of the
#   card held: 16384 rows a slice leave a context of 48,128, 8192 78,848 and 4096 94,208, where the 90k prompt reads at
#   490.6 positions/s; on the whole 16 GB card 16384 leaves 247,808 and stays. `REASONED`, from their choices of the same
#   day: Flash-Next under 12G (126,976), ERNIE under 32G (120,832) and DeepSeek (8192, 768,000) keep their slice.
SLICE_CONTEXT = 100000
FREED_GB = 1             # a card this much emptier than when a kept choice was made chooses again (`_freed`)
RULES = 16               # the rules' version, in what a kept choice was made for: a change to them chooses again
REGISTER_TABLES = 512    # registered RAM over the card memory that maps it: an 8-byte page-table entry a 4 KiB page.
                         # MEASURED node03 2026-10-26: GLM's 142 GiB registered took 281 MiB more of the MI50 at its peak
                         # (measurements/2026-10-26_v0200_r730_rows_node03.md, vram_register.sh); held beside the margin,
                         # since a card filled to it then has no room for them — at 150 GB of RAM a 17.75 GB tier's load
                         # took 1,036 s against 251 s unregistered, and registered nothing in the end
FILES_SHARE = experts_file.FILES_SHARE   # what DeepSeek's experts in RAM leave of what this process may hold (▶ there)
SPILL_MB = 256           # a trial boot Windows gave this much of the PC's RAM in a card's place is the card's refusal
                         # (▶ `_Prober.boots`)


def _a_card(silicon, machine):
    """Whether a worker of `silicon` is a card of its own memory: not the CPU's, and not an OpenCL device that shares the
    PC's RAM (▶ `machine.own_memory`)."""
    return silicon not in NOT_A_CARD or (silicon == machine.silicon and own_memory(machine))


REFUSED_WORKER = re.compile(r"— worker (\d+), (\w+) device (\d+)")


def refused_worker(ex):
    """The worker a boot's refusal names — (worker, silicon, device), from the engine's "— worker 2, x86_avx2 device 1" —
    or None where it names none: the machine's own heap, or an engine that does not say."""
    m = REFUSED_WORKER.search(str(ex))
    return (int(m.group(1)), m.group(2), int(m.group(3))) if m else None


def _pool_refused(ex):
    return "would not allocate the pool" in str(ex) or "allocator refused the pool" in str(ex)


def refused_by_card(ex):
    """Whether a boot's error is the card's refusal of the pool's room: a refusal of the pool that names no worker, or a
    worker that is not the processor's — a CPU socket's refusal is its RAM's (▶ `refused_by_processor`)."""
    return _refused_by_card(ex)


def _refused_by_card(ex):
    if not _pool_refused(ex):
        return False
    w = refused_worker(ex)
    return w is None or w[1] not in CPU_FAMILIES + ("host",)


def _family_refused(ex):
    """Whether a boot failed because a worker's family took back the device it was asked for — an OpenCL family whose
    compiler does not build nn's kernels refuses its card as the boot binds it (▶ khronos_opencl1_base's `bind_device`),
    and the engine then finds no family for that worker."""
    return "no silicon family was offered" in str(ex)


def refused_by_processor(ex):
    """What to say of a boot whose pool a processor's worker refused — its RAM, not a card's memory — or None where none
    did. On a two-socket machine each socket is a worker of its own (`sockets`), its pool on its own node."""
    w = refused_worker(ex)
    if not _pool_refused(ex) or w is None or w[1] not in CPU_FAMILIES + ("host",):
        return None
    said = ("the processor's memory refused worker %d's pool (%s device %d): the RAM free, or a container's memory "
            "limit, is short of what the setup asks of it — not the card's room" % w)
    # ⚖ 2026-11-16 *"the message should say "Remember that on windows you need a page file as big as the GPU to fully use
    #   your RAM""*: Windows counts what a program puts on an NVIDIA card against the commit limit, the RAM and the page
    #   file together, so without a page file the RAM it reports free is not all a program may take (users.md, "The page
    #   file"). The setup's own choice stays as it is.
    if os.name == "nt":
        said += (". Remember that on Windows you need a page file as big as the GPU to fully use your RAM (docs/users.md, "
                 "\"The page file\")")
    return said


def _held(params, workers, mb, machine, integrated=None):
    """A trial boot's sections with each card's pool `mb` larger, so what boots leaves `mb` of every card free when it
    boots for real. `params` one section (the card's) or {worker: section}; `workers` (silicon, device) a worker;
    `integrated` the worker that is an integrated GPU in the CPU's place (a model's `IGPU`), whose pool is the PC's RAM
    and is held nothing — `MEASURED` node03, PoCL standing in, the 35B from the disk under 16 GB with 10 GB held of the card:
    the trial's room grew by the 10 GB in RAM and the limit killed it (measurements/2026-11-26_v180_candidate.md)."""
    grow = lambda text: POOL.sub(lambda m: "nn__expert_cache_l1__size_mb:%d" % (int(m.group(1)) + mb), text, count=1)  # noqa: E731
    if not mb:
        return params
    if isinstance(params, dict):
        return {w: grow(t) if w < len(workers) and _a_card(workers[w][0], machine) and tuple(workers[w]) != integrated else t
                for w, t in params.items()}
    return grow(params)


def _tables_mb(model):
    """The card memory, in MB, that maps the experts a setup registers with its cards (▶ `experts_register`) — a trial
    boot holds it beside the margin, as the registration takes it once the experts are loaded."""
    if not getattr(model, "EXPERTS_REGISTER", False):
        return 0
    return -(-int(getattr(model, "cpu_arena", 0) or 0) // REGISTER_TABLES // 2**20)


# ⭐ WHAT A BOOT PAGE-LOCKS IN THE PC'S RAM FOR ITS CARD ITSELF, UNDER CUDA: the heap every worker registers with its card
#   (`HEAP_MB`, ▶ machine.py) and the embedding table card 0 reads in place (a model's TABLE_BYTES, its
#   `nn__ram_buffer_table`) at the boot; after the load the experts registered with the card (`REGISTERED_GB`) and a
#   tier's landing pad. Windows counts NVIDIA's mapped RAM in a process's Shared Usage as it counts RAM given in a card's
#   place, so a spill there is what is past these. `MEASURED` 2026-11-29, Windows 10 at xesktop, an RTX PRO 6000
#   Blackwell 96 GB through nvidia_cuda12 (driver 595.97): the 35B booted with its placement named held 3,643 MB of the
#   card and 800 MB of Shared Usage — its table 485.5 MB, the heap 256, CUDA's own 58 — and 1.9.0 took that for the
#   card's refusal of every setup (measurements/2026-11-29_windows_cuda_spill_xesktop.md). NVIDIA's OpenCL keeps mapped
#   RAM on the card: the 35B's Shared Usage 58 – 112 MB there (measurements/2026-11-22_windows_card_memory_1080ti.md)
PINNED_FAMILIES = ("nvidia_cuda12",)


def pinned(model):
    """The bytes a boot of `model` page-locks in the PC's RAM for its cards itself, where its family's mapped RAM is
    counted as shared GPU memory (`PINNED_FAMILIES`); 0 elsewhere."""
    if getattr(getattr(model, "m", None), "silicon", None) not in PINNED_FAMILIES:
        return 0
    own = (HEAP_MB << 20) + int(getattr(model, "TABLE_BYTES", 0) or 0)
    own += int(float(getattr(model, "REGISTERED_GB", 0) or 0) * 2**30)
    plan = getattr(model, "CPLAN", None) or getattr(model, "EPLAN", None)
    if plan is not None and (getattr(model, "CARD_GB", 0) or getattr(model, "CARD_TIER", False)):
        own += (expert_tier.PAD_UP + expert_tier.PAD_DOWN) * expert_tier.pad_bytes(plan.slot_bytes)
    return own


def _pad_mb(model):
    """The card memory, in MB, a setup's tier opens its landing pad in through OpenCL 1.2 (▶ `expert_tier.tier`): there the
    pad's mapped RAM is kept on the card as well, so a trial boot holds it beside the margin, as the tier takes it once
    the experts are loaded. `MEASURED` the precision's 5060 Ti through nvidia_opencl1: GLM's auto at max refused at the
    pad with 50 MB kept free (its pad four of its experts and 4 MB, ~58 MB), booted with 150
    (measurements/2026-11-29_streams_opencl1_precision.md ③)."""
    if model.m.silicon not in OPENCL1_FAMILIES or not (getattr(model, "CARD_GB", 0) or getattr(model, "CARD_TIER", False)):
        return 0
    plan = getattr(model, "CPLAN", None) or getattr(model, "EPLAN", None)
    if plan is None:
        return 0
    return -(-(expert_tier.PAD_UP + expert_tier.PAD_DOWN) * expert_tier.pad_bytes(plan.slot_bytes) // 2**20)


def _placement(options):
    """A setup's placement, for what it holds beside its pool (▶ `_Prober._beside`): its options but the tier's size,
    and whether it has a tier."""
    options = options or {}
    tier = float(options.get("card_experts_gb") or 0) > 0
    return tuple(sorted((k, repr(v)) for k, v in options.items() if k != "card_experts_gb")) + (("tier", tier),)


class _Prober:
    def __init__(self, folder, arch, silicon, log, margin_mb=VRAM_MARGIN_MB):
        self.folder, self.arch, self.silicon, self.log = folder, arch, silicon, log
        self.margin_mb = int(margin_mb)
        self.tried = 0
        self.video_tokens = None
        self.answer = None
        # Windows' cards (▶ `_past`): what each boot that fits held of its cards beyond the pools asked of them —
        #   (its placement, its context, the bytes) — the least of them, and the least Windows budgets this process on a
        #   card it boots on; None until a boot has shown them
        self.shown = []
        self.beside = None
        self.budget = None
        # what the last setup whose worker this machine has none of said — a CPU worker on a processor no CPU family takes —
        #   and what the search found of an integrated GPU in its place: said if nothing else runs (▶ `choose`)
        self.missing = None
        self.integrated_note = None
        self.no_room = None          # what the last setup with no room here said (▶ `boots`), said if nothing runs

    def model(self, max_context, options):
        """The architecture's model for these options, unbooted: what it plans, and refuses, before the card."""
        return self.arch(self.folder, Machine(silicon=self.silicon), max_context=max_context, **options)

    def boots(self, max_context, options, then=None):
        """Whether the card holds this setup's pool: booted, then shut down. A refusal of anything but the pool's room is
        raised — the setup is wrong, not too large. `then(model)`, run while it is booted, leaves its answer in
        `self.answer`.
        ⭐ A SETUP THIS MACHINE HAS NO ROOM FOR (the model's `NoRoom`: a cache of experts its RAM leaves too small) does not
        run here, and the search goes on — said if nothing else runs (▶ `choose`)."""
        try:
            model = self.model(max_context, options)
        except NoRoom as ex:
            self.no_room = str(ex)
            self.log("[autotune] %s: this setup does not run here" % ex)
            return False
        machine = model.m
        # a setup with a worker this machine has no device for does not run here, whatever its size: the search goes on
        missing = machine.missing_worker(model.workers())
        if missing:
            declined = getattr(model, "IGPU_DECLINED", None)
            self.missing = missing + ("; %s" % declined if declined else "")
            return False
        igpu = getattr(model, "IGPU", None)
        params = _held(model.device_params(), model.workers(), self.margin_mb + _tables_mb(model) + _pad_mb(model), machine,
                       tuple(igpu) if igpu else None)
        asked = _pools(params, model.workers(), machine)
        pools = [bytes_ for bytes_, _ in asked]
        beside = self._beside(max_context, options)
        if pools and beside is not None and self.budget and max(pools) + beside > self.budget:
            # past Windows' budget before it is booted (▶ `_past`)
            self.log("[autotune] Windows budgets this process %.0f MB of a card, and this setup asks %.0f MB of it with "
                     "the %.0f MB a boot of it holds beside its pool: taken as the card's refusal, not booted"
                     % (self.budget / 2**20, max(pools) / 2**20, beside / 2**20))
            return False
        self.tried += 1
        before = _spilled()
        try:
            if isinstance(params, dict):
                machine.boot(params[0], workers=model.workers(), worker_params=params)
            else:
                machine.boot(params)
            why = self._past(before, asked, pinned(model), max_context, options)
            if why:
                self.log("[autotune] Windows keeps part of this setup off the card (%s): taken as the card's refusal" % why)
                return False
            self.answer = then(model) if then is not None else None
            return True
        except Exception as ex:                                       # noqa: BLE001 — the engine's refusal is a plain error
            if _refused_by_card(ex):
                return False
            said = refused_by_processor(ex)
            if said:
                raise Refused("%s: %s" % (self.folder.path, said)) from ex
            if _family_refused(ex):
                # ⭐ A WORKER'S FAMILY REFUSED ITS DEVICE AS THE SETUP BOOTED — an integrated GPU in the CPU worker's place
                #   whose compiler does not build nn's kernels: this setup does not run here, whatever its size, and the
                #   search goes on (▶ `choose`, which tries the setups with no such worker). The family said why above.
                self.missing = ("a worker's family refused its device as the setup booted (%s): its own line above says why"
                                % ", ".join("%s device %d" % w for w in model.workers()))
                return False
            raise
        finally:
            machine.shutdown()

    def _beside(self, max_context, options):
        """What a boot of these options at `max_context` holds of its cards beside the pools asked of them, as the boots
        that fit have shown it: the most a boot of the same placement held at a context no longer, else the least any
        boot held (the smallest setup's, which `calibrate` boots first); None before any boot.
        ⭐ WHAT LIES BESIDE THE POOL IS THE SETUP'S, NOT THE MACHINE'S. The pool asked is the experts' cache (`POOL`); the
        weights and a conversation's state the pool does not hold are beside it, so it grows with the context and
        changes with the placement — a tier lent the cache's unreached rows holds its keys and values in the pool. Not
        the tier's size, which is the pool's. `MEASURED` on the xesktop (RTX PRO 6000, Windows, nvidia_cuda12, 1.9.1),
        Inkling 2 Mini with about 15 GB of the card left to it: with no tier, 1,371 MB beside the pool at 4,096
        positions and 12,863 MB at 698,368; its least tier lent the cache's rows boots at 4,096 with 1,371 MB beside,
        and the 12,863 MB, held as the machine's for the whole search, refused it before it booted: no tier
        (measurements/2026-11-29_windows_lent_tier_xesktop.md)."""
        key = _placement(options)
        same = [b for k, c, b in self.shown if k == key and c <= max_context]
        return max(same) if same else self.beside

    def _past(self, before, asked, own=0, max_context=0, options=None):
        """Why the boot just made holds more than its cards keep, as Windows counts it, or None — None on another
        system, where a card refuses what it cannot hold. `before` is what `_spilled` said before the boot, `asked`
        each card's (bytes asked of it, its family) (▶ `_pools`), `own` what the boot page-locks for its cards itself
        (▶ `pinned`), which no spill is; `max_context` and `options` the setup booted, for what it holds beside its
        pool (▶ `_beside`).
        ⭐ ON WINDOWS A CARD DOES NOT REFUSE WHAT IT CANNOT HOLD. Short of the card's whole size the request is taken,
        and what does not fit is kept in the PC's RAM and brought to the card and back at every use: as "shared GPU
        memory" where the driver gives it so, and where NVIDIA's OpenCL keeps it itself in no counter at all. So a
        setup past the card's memory boots, and one that tries setups until one is refused settles a little past the
        card. `MEASURED` on a GTX 1080 Ti through `nvidia_opencl1` (Windows 10 19045, driver 582.28; Windows' budget for
        the process 10,338 MB of the card's 11,106), the 35B with its whole context: a 3.5 GB tier holds 10,570 MB of
        the card, 1,813 MB beside its pool, and answers at 11.6 tokens/s; a 4.0 GB tier — which the card takes, and
        which this once chose — holds 10,074 MB, 804 MB beside its pool, a GiB of it in RAM, at 0.36 tokens/s. Three
        signs, each the card's refusal here:
          · RAM given it as shared GPU memory (`SPILL_MB`);
          · a card's memory in use past Windows' budget for the process, which the system moves to RAM as another
            program wants the card;
          · less of a card in use beside the pool than a boot of the setup that fits holds there (▶ `_beside`): the
            difference is in RAM already.
        And a setup whose pool and `beside` are past the budget is not booted at all (▶ `boots`)."""
        held = _settled()
        if held is None:
            return None
        given = spilled(held) - (before or 0) - own
        if given > SPILL_MB << 20:
            return "%.0f MB of the PC's RAM given it as shared GPU memory" % (given / 2**20)
        budgets = card_budgets() or {}
        pools = [bytes_ for bytes_, _ in asked]
        # an OpenCL family fills a pool as it makes it, so the card counts it at once; another's may not be counted yet
        filled = all(family in OPENCL_FAMILIES for _, family in asked)
        why = past_the_card(held, budgets, pools if filled else [])
        if why:
            return why
        on_cards = sorted(((d, a) for a, (d, _, _) in held.items()), reverse=True)[:len(pools)]
        if not pools or len(on_cards) < len(pools):
            return None
        beside = min(d - p for p, (d, _) in zip(sorted(pools, reverse=True), on_cards))
        fits = self._beside(max_context, options)
        if fits is not None and beside < fits - (SPILL_MB << 20):
            return ("%.0f MB of a card in use beside the pool asked of it, where a boot of this setup that fits holds "
                    "%.0f MB: the rest is in the PC's RAM" % (beside / 2**20, fits / 2**20))
        self.shown.append((_placement(options), max_context, beside))
        self.beside = min(self.beside, beside) if self.beside is not None else beside
        known = [budgets[a][1] for _, a in on_cards if budgets.get(a, (0, 0))[1]]
        self.budget = min(known) if known else None
        return None

    def calibrate(self, options, takes):
        """On Windows, the smallest setup booted once before any other, for what a boot that fits holds of its card
        beside the pool asked of it (▶ `_past`). Nothing on another system; a setup that does not boot shows nothing,
        and the first that fits then does."""
        if cards_held() is None:
            return
        small = dict(options, experts_on="cpu") if "experts_on" in takes and "experts_on" not in options else options
        try:
            self.boots(MIN_CONTEXT, small)
        except Exception:                                   # noqa: BLE001 — a setup wrong in itself is said where it is chosen
            pass

    def position_bytes(self, max_context, options):
        """What one more position costs a conversation's state near `max_context`, in bytes — the model's own sizes,
        before any boot. The pool may hold more a position than the state (GLM's index beside its latents), which only
        leaves the card's margin wider."""
        model = self.model(max_context, options)
        zeros = collections.defaultdict(int)
        size = lambda n: sum(b for _, b in model.state_regions(n, zeros))          # noqa: E731
        return (size(max_context) - size(max_context - CTX_STEP)) / CTX_STEP


def _spilled():
    """The bytes of the PC's RAM this process holds in a card's place, as Windows counts them (▶ `system.spilled`);
    None where the system does not say — another system, where a card refuses what it cannot hold."""
    held = cards_held()
    return None if held is None else spilled(held)


def _settled(wait=0.5, tries=6):
    """`cards_held`, read again until two readings a moment apart agree: Windows counts an allocation a moment after
    it is made (`MEASURED` through CUDA's driver API on a GTX 1080 Ti: a GiB allocated and written showed at the next
    reading; NVIDIA's OpenCL, waited for, at once). None on another system, at once."""
    held = cards_held()
    for _ in range(tries if held is not None else 0):
        time.sleep(wait)
        again = cards_held()
        if again == held:
            break
        held = again
    return held


def past_cards(model=None):
    """Why this process, a model booted in it, holds more than its cards keep as Windows counts it — RAM given it as
    shared GPU memory past what `model` page-locks for them itself (▶ `pinned`), or a card's memory in use past
    Windows' budget for the process (▶ `_Prober._past`) — or None; None on another system. What a config that names its
    own placement is told of, where no setup was tried."""
    held = _settled()
    if held is None:
        return None
    given = spilled(held) - (pinned(model) if model is not None else 0)
    if given > SPILL_MB << 20:
        return "%.0f MB of the PC's RAM given it as shared GPU memory" % (given / 2**20)
    return past_the_card(held, card_budgets() or {}, [])


def _pools(params, workers, machine):
    """What a boot's sections ask of each card — (the bytes of its pool, its family) for every worker that is a card of
    its own memory (▶ `POOL`); `params` one section (the card's) or {worker: section}, `workers` (silicon, device) a
    worker."""
    sections = params if isinstance(params, dict) else {0: params}
    return [(int(m.group(1)) << 20, workers[w][0]) for w, text in sorted(sections.items())
            if w < len(workers) and _a_card(workers[w][0], machine) for m in [POOL.search(text)] if m]


def _vendor_cards():
    """(the cards' names and memory as their vendor's tool says them, "" where there is none; the bytes each card holds
    now, [] where the tool does not say) — what a card holds now is not in what a choice is kept under, which a card's
    own idle memory would change from one boot to the next."""
    for cmd in (["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--csv"]):
        if shutil.which(cmd[0]):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            rows = [[c.strip() for c in l.split(",")] for l in out.splitlines() if l.strip()]
            if cmd[0] == "nvidia-smi":                 # name, total MiB, used MiB
                col, scale = 2, 2**20
            else:                                      # a header, then a card a row; the used memory in bytes
                head, rows = rows[0] if rows else [], rows[1:]
                col, scale = next((i for i, h in enumerate(head) if "Used" in h), None), 1
                rows = [head] + rows if col is None else rows
            try:
                used = [int(r[col]) * scale for r in rows] if col is not None else []
            except (IndexError, ValueError):
                used = []
            return " | ".join(", ".join(c for i, c in enumerate(r) if i != col) for r in rows), used
    return "", []


def card_memory():
    """Each card's memory in bytes, as its vendor's tool says it, in the order the runtime numbers the cards — the
    tool's order, narrowed by the `*_VISIBLE_DEVICES` list the runtime honours — or None where no tool says.
    ASSUMED: the vendor tool lists the cards in the runtime's order (both by PCI bus on the boxes we run); a tool that
    did not would compare the wrong cards."""
    for cmd in (["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                ["rocm-smi", "--showmeminfo", "vram", "--csv"]):
        if not shutil.which(cmd[0]):
            continue
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        rows = [[c.strip() for c in l.split(",")] for l in out.splitlines() if l.strip()]
        try:
            if cmd[0] == "nvidia-smi":                 # total MiB, a card a row
                sizes, visible = [int(r[0]) << 20 for r in rows], "CUDA_VISIBLE_DEVICES"
            else:                                      # a header, then a card a row
                col = next(i for i, h in enumerate(rows[0]) if "Total Memory" in h and "Used" not in h)
                sizes, visible = [int(r[col]) for r in rows[1:]], "HIP_VISIBLE_DEVICES"
        except (IndexError, ValueError, StopIteration):
            continue
        for name in (visible, "ROCR_VISIBLE_DEVICES") if visible != "CUDA_VISIBLE_DEVICES" else (visible,):
            said = os.environ.get(name)
            if said:
                try:
                    sizes = [sizes[int(k)] for k in said.split(",") if k.strip()]
                except (IndexError, ValueError):
                    return None
        return sizes or None
    return None


def _freed(then, now):
    """Whether a card holds FREED_GB less now than when a kept choice was made — another program, or another server,
    held it then — so the choice is made again for the card as it is."""
    return bool(then and now and len(then) == len(now) and any(a - b > FREED_GB * 2**30 for a, b in zip(then, now)))


def _ram_gb():
    """The machine's RAM as a boot sees it, steady from one boot to the next: the cgroup's limit where there is one,
    else the total (not what is free now, which moves with the system's cache)."""
    total = memory()[0]
    try:
        with open("/proc/self/cgroup") as f:
            path = next(l.strip().split(":", 2)[2] for l in f if l.startswith("0::"))
        with open(os.path.join("/sys/fs/cgroup", path.lstrip("/"), "memory.max")) as f:
            said = f.read().strip()
        if said != "max":
            total = min(total, int(said))
    except (OSError, StopIteration, ValueError):
        pass
    return total >> 30


def _release(engine, silicon):
    """The code a boot runs, as a digest of its files: the engine module (`engine`, its path), the family that drives the
    card — `silicon_families/` beside the module in a release, `build/silicon_families/` in the development tree — and the
    runtime's Python. ⚖ 2026-10-17 *"autotune should run every time if it is not too slow, or at least after every
    update"*: an update can change the memory a boot takes while the rules stay, so a choice is kept for one release only.
    `MEASURED` 2026-10-17 on the precision (measurements/2026-10-17_v0110rc2_artifacts, server_tests.log): the 35B started
    in 54 and 66 s choosing against 34-40 s keeping."""
    lib = os.path.dirname(os.path.abspath(engine))
    family = "libsilvann_%s%s" % (silicon, LIBRARY_SUFFIX)
    files = ([engine] + [os.path.join(lib, d, family) for d in ("silicon_families", os.path.join("build", "silicon_families"))]
             + sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))))
    h = hashlib.md5()
    for f in files:
        if os.path.isfile(f):
            h.update(os.path.basename(f).encode())
            with open(f, "rb") as data:
                for block in iter(lambda: data.read(1 << 20), b""):
                    h.update(block)
    return h.hexdigest()[:16]


def rates_file(folder, machine):
    """Where a program's autotune keeps its rates (▶ lisp/autotune.lisp): `autotune_rates_<family>_<digest>` in the model
    folder, the digest of what autotune.json's choice is kept under that a product's speed turns on — the rules, the
    silicon family, the cards as their vendor's tool names them and the release (⚖ 2026-12-24 "the rates file keyed by card
    and release, as autotune.json is") — so a pack moved to another card, or an update, measures again."""
    where = machine.silicon
    key = json.dumps({"rules": RULES, "silicon": where, "cards": _vendor_cards()[0],
                      "release": _release(machine.e.__file__, where)}, sort_keys=True)
    return os.path.join(os.path.abspath(folder), "autotune_rates_%s_%s" % (where, hashlib.md5(key.encode()).hexdigest()[:12]))


def _key(where, cards, max_context, options, video_tokens=None, release=None):
    return json.dumps({"rules": RULES, "silicon": where, "cards": cards, "ram_gb": _ram_gb(), "release": release,
                       "max_context": max_context, "options": options, "video_tokens": video_tokens}, sort_keys=True)


def _remembered(folder, key):
    try:
        with open(os.path.join(folder.path, "autotune.json")) as f:
            got = json.load(f)
        if got.get("key") == key:
            return got
    except (OSError, ValueError):
        pass
    return None


def _remember(folder, key, options, max_context, why, used):
    try:
        kept = _measures(folder)
        with open(os.path.join(folder.path, "autotune.json"), "w") as f:
            json.dump({"key": key, "options": options, "max_context": max_context, "why": why, "card_used": used,
                       "chosen": datetime.datetime.now().isoformat(timespec="seconds"), "measured": kept}, f, indent=2)
    except OSError:
        pass                          # a read-only folder chooses again at each boot


def _measures(folder):
    """What `silicon` measured and kept in the folder's autotune.json, by its key: {} where nothing is."""
    try:
        with open(os.path.join(folder.path, "autotune.json")) as f:
            return dict(json.load(f).get("measured") or {})
    except (OSError, ValueError, AttributeError):
        return {}


def _measure_kept(folder, key, value):
    """`value` kept under `key` in the folder's autotune.json, beside the setup it holds."""
    path = os.path.join(folder.path, "autotune.json")
    try:
        try:
            with open(path) as f:
                got = json.load(f)
        except (OSError, ValueError):
            got = {}
        got.setdefault("measured", {})[key] = value
        with open(path, "w") as f:
            json.dump(got, f, indent=2)
    except OSError:
        pass                          # a read-only folder measures again at each boot


def silicon(path, options=None, log=print):
    """The silicon to boot `path`'s model on: None — the machine's own choice — or "cpu" where that choice is an integrated
    GPU, the only GPU, and the cores beside it ran the model's products faster: a token's picks of one layer's experts
    counted for every layer, and the head, at the model's widths (▶ PROBE_READINGS). Measured once for this machine and
    the model's shapes, kept in its autotune.json."""
    machine = Machine()
    where = machine.silicon
    if where not in OPENCL_FAMILIES or own_memory(machine):
        return None
    folder = ModelFolder(path)
    from . import ARCHITECTURES
    arch = ARCHITECTURES.get(folder.architecture)
    if arch is None:
        return None
    try:
        model = arch(folder, Machine(silicon=where), max_context=MIN_CONTEXT, **(options or {}))
    except Exception:                                       # noqa: BLE001 — a setup refused here is refused at its boot
        return None
    shapes = _shapes(model, head=True)
    if not shapes:
        return None
    # as a token runs them: a layer's experts every layer, the head once
    layers = len(getattr(model, "run_layers", None) or ()) or int(getattr(model, "LAYERS", 1) or 1)
    weights = [layers] * (len(shapes) - 1) + [1] if len(shapes) > 1 else [1]
    names = [c["card"] for c in machine.e.cards()]
    key = json.dumps({"rules": RULES, "integrated": where, "cards": names, "cores": machine.cpu, "shapes": shapes,
                      "weights": weights, "release": _release(machine.e.__file__, where)}, sort_keys=True)
    kept = _measures(folder).get(key)
    if kept is None:
        timed = _against_cores(where, 0, machine.cpu, shapes, weights)
        if timed is None:
            return None
        kept = {"integrated_ms": timed[0] * 1e3, "cores_ms": timed[1] * 1e3,
                "measured": datetime.datetime.now().isoformat(timespec="seconds")}
        _measure_kept(folder, key, kept)
    faster = kept["cores_ms"] < kept["integrated_ms"]
    log("[autotune] the integrated GPU (%s) against the cores (%s): a token's experts' and head's products %.1f ms on it, "
        "%.1f on the cores — %s" % (where, machine.cpu, kept["integrated_ms"], kept["cores_ms"],
                                    "the cores run the model" if faster else "the integrated GPU runs it"))
    return "cpu" if faster else None


def choose(path, max_context, options=None, silicon=None, fresh=False, log=print, video_tokens=None, margin_mb=None):
    """(options, max_context, why): the config's `options`, completed for this machine, the context the card holds, and
    one line saying what was chosen and why. `max_context` `"max"`: as many positions as the card holds beside the model,
    up to the model's own length — and a tier of experts only once the context is that whole length (⚖ 2026-10-14); or a
    number of positions, the same up to it. `video_tokens`: the config's `max_tokens_per_video`, which the server's RAM holds while a video is
    read (▶ `vision.video_ram`). `fresh` tries again what the folder remembers. `margin_mb`: the config's `vram_margin_mb`,
    what each card keeps free (VRAM_MARGIN_MB where it says nothing)."""
    margin_mb = VRAM_MARGIN_MB if margin_mb is None else int(margin_mb)
    options = {k: v for k, v in (options or {}).items() if not (k in PLACEMENT and v == "auto")}
    folder = ModelFolder(path)
    from . import ARCHITECTURES
    arch = ARCHITECTURES.get(folder.architecture)
    if arch is None:
        raise Refused("no runtime for a %r model" % folder.architecture)
    takes = set(inspect.signature(arch.__init__).parameters)
    retired_options(options, takes)
    from . import experts_placement                     # `experts_from` "card", "ram" or "disk" as the runtime's own two
    options = experts_placement(arch, os.path.basename(folder.path), options)
    # ⚖ 2026-10-14 *"it should be auto sized and just be a yes/no"*: `card_experts` "yes" (the default) has the card's
    #   tier of experts sized here, "no" has none; `card_experts_gb` pins a size instead. ⛔ A NUMBER, WHERE THE MODEL TAKES
    #   `card_experts` ITSELF, IS ITS OWN — DeepSeek's experts 0 .. n-1 of every layer kept on the cards — and stays in the
    #   options: taken as the yes or no it was dropped, and a DeepSeek config's share booted with every expert on the CPU
    #   (`MEASURED` 2026-10-28: a ring machine's programs composed without it, 78.5 GB resident)
    share = options.get("card_experts")
    if not ("card_experts" in takes and isinstance(share, int) and not isinstance(share, bool)):
        if str(options.pop("card_experts", "yes")).lower() in ("no", "false", "0") and "card_experts_gb" not in options:
            options["card_experts_gb"] = 0
    # a tier's size, or the CPU's integer arithmetic, named without `experts_on`: the experts on the CPU, where they are
    #   the only place they apply, and the rest chosen around them (a Qwen model's experts default to the card)
    if "experts_on" in takes and "experts_on" not in options and (
            float(options.get("card_experts_gb") or 0) or options.get("experts_int8")):
        options["experts_on"] = "cpu"
    most = max_context == "max"
    top = model_length(folder) if most else int(max_context)
    placement = [k for k in PLACEMENT if k in takes]
    named = placement and all(k in options for k in placement) or options.get("experts_on") == "card"
    if named and not most:
        return options, top, "the config's placement (%s), as it is" % ", ".join(
            "%s %s" % (k, options[k]) for k in PLACEMENT if k in options)
    machine = Machine(silicon=silicon)
    where = machine.silicon
    if where in NOT_A_CARD and not own_memory(machine):
        ctx = min(top, NO_CARD_CONTEXT) if most else top
        why = "%s, not a card of its own: the model's own defaults, the context %d" % (where, ctx)
        # an integrated GPU's pool is refused the pictures' room the model sets aside by default (`MEASURED` 2026-10-14
        #   on the precision: the 27B through OpenCL 1.2 boots with picture_pixels 0, and not with its 4 MP — since
        #   v0.7.0): pictures there are read on the CPU unless the config gives them room
        if where == "intel_opencl1_igpu" and "picture_pixels" in takes and "picture_pixels" not in options:
            options = dict(options, picture_pixels=0)
            why += ", pictures read on the CPU (picture_pixels in the config's options gives them room in the pool)"
        return options, ctx, why
    names, used = _vendor_cards()
    key = _key(where, [c["card"] for c in machine.e.cards()] + [names], max_context, dict(options, vram_margin_mb=margin_mb),
               video_tokens, _release(machine.e.__file__, where))
    got = None if fresh else _remembered(folder, key)
    if got and _freed(got.get("card_used"), used):
        log("[autotune] the card holds less than when its setup was chosen (%s): chosen again" % got["chosen"])
        got = None
    if got:
        return got["options"], got["max_context"], "%s — as chosen %s, kept in autotune.json" % (got["why"], got["chosen"])
    p = _Prober(folder, arch, silicon, log, margin_mb)
    p.video_tokens = video_tokens
    p.calibrate(options, takes)
    # ⭐ A NUMBER IS "max" UP TO IT (⚖ 2026-11-09 *"i thought auto would give you all of the context possible by
    #   shrinking the temporary expert block"*): the context as much as the card holds beside the model up to the number,
    #   and a tier only once the context is the whole number — or, lent the cache's rows a conversation has not reached,
    #   the least the model takes (▶ `_setup`). `MEASURED` the precision 2026-11-09 (RTX 5060 Ti 16 GB, Flash-Next from
    #   the disk at 62 GB, measurements/2026-11-08_owed_rows_precision.md ②d): 100,384 asked was halved to 50,192 and a
    #   4.5 GB tier, where 90,973 boots with none.
    found = _setup(p, top, options, takes, grow=True)
    # the model's own slice larger than STREAM_ROWS, and the context beside it short of SLICE_CONTEXT: halved and chosen
    #   again (▶ SLICE_CONTEXT), the first that leaves the context that long, else STREAM_ROWS's
    rows = _own_stream_rows(p)
    while (found is not None and "stream" not in options and found[0].get("stream") == rows and rows > STREAM_ROWS
           and found[1] < min(top, SLICE_CONTEXT)):
        rows = max(STREAM_ROWS, rows // 2)
        log("[autotune] %d rows a slice left a context of %d: tried again with %d" % (found[0]["stream"], found[1], rows))
        p.slice_rows, before = rows, found
        found = _setup(p, top, options, takes, grow=True)
        if found is None:
            p.slice_rows, found = before[0]["stream"], before
            break
    # ⭐ WHERE THE WORKER BESIDE THE CARD DOES NOT RUN HERE (▶ `boots`): the integrated GPU's place the CPU's again, and —
    #   where that worker was the embedding's alone, a dense model's on an OpenCL 1.2 card (▶ qwen3_5.py `embed_on`) — no
    #   worker beside the card, the table read on the card. A PC with no AVX2 and an integrated GPU whose compiler does not
    #   build nn's kernels runs a model that fits its card so.
    missing = p.missing
    for key, value in (("igpu_cpu", "no"), ("embed_on", "card")):
        if found is not None or not p.missing or key not in takes or key in options:
            continue
        log("[autotune] %s — tried again with %s '%s'" % (p.missing, key, value))
        options = dict(options, **{key: value})
        found = _setup(p, top, options, takes, grow=True)
    p.missing = missing if found is None else p.missing
    if found is None and p.missing:
        # nothing ran, and some setup needed a worker this machine has none of: that, not the card's size, is the reason
        raise Refused("%s: no setup runs here — %s%s" % (folder.path, p.missing,
                                                         "; %s" % p.integrated_note if p.integrated_note else ""))
    if found is None:
        moe = bool(getattr(p.model(MIN_CONTEXT, options), "MOE", False)) or "experts_on" not in takes and "card_experts_gb" in takes
        raise Refused("%s does not fit this card even at a %d-token context%s: a larger card, or a smaller pack%s"
                      % (folder.path, MIN_CONTEXT, " with its experts on the CPU" if moe else "",
                         "; the setups with its experts from the disk: %s" % p.no_room if p.no_room else ""))
    chosen, ctx, why = found
    chosen, why = _table(p, ctx, chosen, why)
    why += "; the context %d, %s" % (ctx, ("the model's whole length" if most else "as asked") if ctx == top else
                                     "as much as the card holds beside the model" + ("" if most else ", of %d asked" % top))
    why = "%s; %d MB of the card kept free (%d setups tested)" % (why, margin_mb, p.tried)
    _remember(folder, key, chosen, ctx, why, used)
    return chosen, ctx, why


def _table(p, ctx, options, why):
    """(options, why) with a model's n-gram table placed (NN-185): Flash-Next's `ngram_from`, DeepSeek's `engram_in` —
    the model's own choice for these options (▶ `ram_table.place`: RAM where it fits beside the experts' memory chosen
    here, the process's own and the system's share), kept with the setup and said in its line. A config's word stays."""
    model = p.model(ctx, options)
    table = getattr(model, "TABLE", None)
    if table is None:
        return options, why
    option, where, need, beside, noun = table
    from .ram_table import WHERE_SAID, said_where
    if options.get(option, "auto") == "auto":
        options = dict(options, **{option: where})
        return options, why + "; %s %s" % (noun, said_where(where, need, beside))
    return options, why + "; %s %s, as the config says" % (noun, WHERE_SAID[where])


def model_length(folder):
    """The longest conversation the model was made for: its configuration's `max_position_embeddings` — or less where its
    runtime holds less (its architecture's `longest_context`, where it has one). A configuration that names no
    `max_position_embeddings` (Inkling 2's says `model_max_length`) has its runtime's `longest_context` for its length,
    and NO_CARD_CONTEXT where that runtime has none either."""
    c = folder.config
    named = (c.get("text_config") or c).get("max_position_embeddings")
    from . import ARCHITECTURES
    longest = getattr(ARCHITECTURES.get(folder.architecture), "longest_context", None)
    held = longest(c) if longest else None
    if not named:
        return held or NO_CARD_CONTEXT
    return min(int(named), held) if held else int(named)


def _most(p, options, top):
    """The largest context up to `top` the card boots with these options, the margin held: `top` itself where it boots;
    else the largest in steps of CTX_STEP that does — None where not even MIN_CONTEXT boots."""
    if p.boots(top, options):
        return top
    if not p.boots(MIN_CONTEXT, options):
        return None
    lo, hi = MIN_CONTEXT // CTX_STEP, -(-top // CTX_STEP)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if p.boots(mid * CTX_STEP, options):
            lo = mid
        else:
            hi = mid
    return lo * CTX_STEP


def _least(p, ctx, options):
    """The least tier the model takes, a slot a layer, in steps of STEP_GB — where a tier at the context `ctx` would be
    lent the cache's rows a conversation has not reached (its `LEND`, NN-93); None where it would not."""
    model = p.model(ctx, dict(options, card_experts_gb=TIER_MAX_GB))
    if not getattr(model, "LEND", None):
        return None
    return -(-model.TIER_LEAST // int(STEP_GB * 2**30)) * STEP_GB


def _tier_from_disk(p, options):
    """Whether the model takes a card's tier fed from the disk's cache beside these options (NN-164): Flash-Next, a Qwen
    MoE, GLM and DeepSeek on one socket or two (each part of an expert from its socket's cache, NN-217). Asked of the
    largest tier, which the model plans without booting: a model whose experts are large takes no
    tier under a slot a MoE layer (its `TIER_LEAST`; GLM's past 0.5 GB), so the least step says nothing of whether it
    takes one."""
    try:
        p.model(MIN_CONTEXT, dict(options, card_experts_gb=TIER_MAX_GB))
        return True
    except Refused:
        return False


def _integrated(p, cpu, options, takes):
    """(the setup, the integrated GPU's worker) where the model gives the CPU worker's part to an integrated GPU beside the
    card in `cpu` — `igpu_cpu` auto or yes, the experts in RAM or read from the disk into its cache — or None where it
    does not. A card's tier beside it is sized after, as the CPU's is (NN-216)."""
    if "igpu_cpu" not in takes or options.get("igpu_cpu", "auto") in ("no", False) or cpu.get("experts_from") not in ("ram", "disk"):
        return None
    setup = dict(cpu)
    try:
        igpu = getattr(p.model(MIN_CONTEXT, setup), "IGPU", None)
    except Refused:
        return None
    return (setup, igpu) if igpu is not None else None


# ⭐ AN INTEGRATED GPU AGAINST THE CORES BESIDE IT, MEASURED (⚖ 2026-11-25 *"go with the boot measurement"* · *"if server
#   type chips also have igpus then it becomes less defined"*). An integrated GPU reads the PC's RAM as the cores do, so
#   which of them runs a model's products faster is their two sizes, not a rule: `MEASURED` on a Xeon E-2388G (8 cores,
#   AVX2) and its UHD P750 (32 units; measurements/2026-11-25_nn214_intel_opencl_phoenixnap.md), Inkling 2 Mini 6.5
#   tokens/s on the cores alone and 4.6 with the GPU's help; a laptop's the other way (NN-142, as the architect relayed it:
#   the 35B-A3B 5 → 12 tokens/s with its integrated GPU in the CPU worker's place). So where an integrated GPU would take
#   a model's work — in the CPU worker's place beside a card (`_setup`), or as the only GPU (`silicon`) — the products a
#   token runs, at the model's own shapes and widths, are timed on it and on the cores, and the faster keeps the work.
PROBE_READINGS = 5
# ⛳ WARMED FIRST, half a second of the products at least: the cores' clocks rise with their load, and a reading of cores at
#   rest is the processor's idle clock, not its speed. `MEASURED` on the box above (`box/boot_measure/`): the cores at rest
#   (`schedutil`, 800 MHz) read a token's products 117 ms against the GPU's 60 — the GPU chosen — and 52 ms by the sixth
#   machine in a row; the GPU 60 at every one.
PROBE_WARM_S = 0.5
# a machine of one worker with nn's span and a pool of buffers: the main class each shape's codes, the logits class its
#   scales, `x` and answer — nn boots its span only with a model's shape named too (▶ main/silvann_base_repl.py's NN_POOLS,
#   which these follow)
PROBE_POOLS = """nn__buffer_resid__size_bytes:4096
nn__buffer_resid__qty:8
nn__buffer_main__size_bytes:%(main)d
nn__buffer_main__qty:%(qty)d
nn__buffer_attn_out__size_bytes:4096
nn__buffer_attn_out__qty:4
nn__buffer_logits__size_bytes:%(small)d
nn__buffer_logits__qty:%(smalls)d
nn__buffer_partials__size_bytes:4096
nn__buffer_partials__qty:4
nn__expert_cache_l1__size_mb:8
nn__cartridge_sink__tokens:4
nn__cartridge_sink__bytes_per_token_layer:512
nn__cartridge_tq4__tokens:16
nn__cartridge_tq4__bytes_per_token_layer:512
nn__cartridge_tq6__tokens:16
nn__cartridge_tq6__bytes_per_token_layer:512
nn__cartridge_fp32__tokens:16
nn__cartridge_fp32__bytes_per_token_layer:512
nn__model__kv_cache_layers_fullattn:1
nn__model__kv_cache_layers_deltanet:3
nn__conversation__text_size_kb:4
nn__deltanet_state__bytes_per_layer:4096
nn__model__layer_types:dddf
nn__ram_buffer_result__size_bytes:65536
nn__ram_buffer_result__qty:16
nn__ram_buffer_experts__size_bytes:4096
nn__ram_buffer_experts__qty:1
nn__ram_buffer_table__size_bytes:128
nn__ram_buffer_table__qty:1
"""


def _shapes(model, head=False):
    """The products the comparison times, as (rows, cols, bits): a token's picks of one layer's experts — their gate and up
    as one matrix, their downs as one — read off the model's expert plan, and with `head` its head; [] where the model has
    none of them (no expert plan, or widths no product door takes)."""
    shapes = []
    plan, k, h = getattr(model, "EPLAN", None), getattr(model, "TOPK", None), getattr(model, "H", None)
    if plan is not None and k and h:
        up_rows, down_rows = plan.up_lut // 2, plan.down_lut // 2
        if up_rows and down_rows and plan.up_data % up_rows == 0 and plan.down_data % down_rows == 0:
            up_row, down_row = plan.up_data // up_rows, plan.down_data // down_rows
            bits = up_row * 8 // h
            if bits in (4, 8) and up_row * 8 == bits * h and (down_row * 8) % bits == 0:
                shapes += [(k * up_rows, h, bits), (down_rows, k * (down_row * 8 // bits), bits)]
    vocab, head_bits = getattr(model, "VOCAB", None), getattr(model, "HEAD_BITS", None)
    if head and vocab and h and head_bits in (4, 8):
        shapes.append((vocab, h, head_bits))
    return shapes


def products_seconds(family, device, shapes, readings=PROBE_READINGS):
    """The seconds `family`'s device `device` takes for each of `shapes` — (rows, cols, bits): nn's product over random
    codes, scales and `x`, its answer read back so a card's queue is done — the best of `readings` each, after runs of
    them all that warm it (▶ PROBE_WARM_S; an OpenCL card builds its program at its first). A machine of that one worker, booted for it
    and shut down."""
    import numpy as np
    main = -(-max(r * c * b // 8 for r, c, b in shapes) // (1 << 20)) << 20
    small = -(-max(max(r, c) * 2 for r, c, _ in shapes) // 4096) * 4096
    qty, smalls = len(shapes) + 1, 3 * len(shapes) + 1
    m = Machine(silicon=family)
    m.boot(PROBE_POOLS % {"main": main, "qty": qty, "small": small, "smalls": smalls},
           alloc_mb=(qty * main + smalls * small >> 20) + 64, workers=[(family, device)])
    try:
        m.act_as(0)
        rng = np.random.default_rng(0)
        calls = []
        for i, (rows, cols, bits) in enumerate(shapes):
            m.buffer(rows * cols * bits // 8, "probe_codes%d" % i, rng.integers(0, 256, rows * cols * bits // 8, dtype=np.uint8).tobytes())
            m.buffer(rows * 2, "probe_scales%d" % i, rng.uniform(0.01, 0.05, rows).astype("<f2").tobytes())
            m.buffer(cols * 2, "probe_x%d" % i, rng.uniform(-1.0, 1.0, cols).astype("<f2").tobytes())
            out = m.buffer(rows * 2, "probe_out%d" % i)
            calls.append(("(begin (nn__turboquant__gemv probe_codes%d probe_scales%d probe_x%d probe_out%d %d %d %d) 0)"
                          % (i, i, i, i, rows, cols, bits), out))

        def once(text, out):
            a = time.perf_counter()
            m.must(text, "a product the integrated GPU is measured by")
            m.read(out, 2)
            return time.perf_counter() - a
        spent, a = 0.0, time.perf_counter()
        while spent < PROBE_WARM_S:
            for text, out in calls:
                once(text, out)
            spent = time.perf_counter() - a
        return [min(once(text, out) for _ in range(readings)) for text, out in calls]
    finally:
        m.shutdown()


def _against_cores(family, device, cores, shapes, weights=None):
    """(the integrated GPU's seconds, the cores' seconds) for `shapes`, each shape's counted `weights[i]` times (once where
    none are given) — or None where either refused to run them."""
    weights = weights or [1] * len(shapes)
    try:
        timed = products_seconds(family, device, shapes), products_seconds(cores, 0, shapes)
    except Exception:                                       # noqa: BLE001 — a probe that does not run decides nothing
        return None
    return tuple(sum(w * t for w, t in zip(weights, each)) for each in timed)


def _takes_card(p, options):
    """Whether the model takes its experts on the card beside these options — GLM's tensor-parallel group does not, its
    cards a tier of the experts on the CPU."""
    try:
        p.model(MIN_CONTEXT, dict(options, experts_on="card"))
        return True
    except Refused:
        return False


def _takes_cpu(p, options):
    """Whether the model takes its experts on the CPU beside these options — Inkling 2 over a group of cards does not,
    every expert a card's share."""
    try:
        p.model(MIN_CONTEXT, dict(options, experts_on="cpu", experts_from="ram"))
        return True
    except Refused:
        return False


def _takes_tier(p, options):
    """Whether the model takes a card's tier of its experts beside these options — MiniCPM5 does not: sixteen picks a
    position, where a tier's visit takes a grouped launch's twelve. Asked of the largest tier, which the model plans
    without booting (as `_tier_from_disk` asks)."""
    try:
        p.model(MIN_CONTEXT, dict(options, card_experts_gb=TIER_MAX_GB))
        return True
    except Refused:
        return False


def _own_stream_rows(p):
    """The rows a slice the model asks for: its class's own `STREAM_ROWS` where it names one (Qwen 4's program and
    DeepSeek, ▶ qwen4_exp.py, deepseek4.py), else its model type's in STREAM_ROWS_OF, else STREAM_ROWS."""
    return getattr(p.arch, "STREAM_ROWS", None) or STREAM_ROWS_OF.get(p.folder.architecture, STREAM_ROWS)


def _stream_rows(p):
    """The rows a slice for this choice: the model's own, or the smaller one `choose` halved it to (`p.slice_rows`)."""
    return getattr(p, "slice_rows", None) or _own_stream_rows(p)


def _streams(p, options):
    """Whether the model takes `stream` beside these options before its tier is sized — GLM's does; Qwen's refuses one
    without a named `card_experts_gb` (▶ qwen3_5.py's `_plan`), and keeps its prompt as it was."""
    try:
        p.model(MIN_CONTEXT, dict(options, stream=_stream_rows(p)))
    except Refused:
        return False
    return True


def _streamed(p, ctx, options):
    """Whether the model streams its prompt with these options, which name `stream`: Inkling's takes one without a tier
    and streams only through a card's tier (its `STREAM`); the others refuse a stream they would not run."""
    return getattr(p.model(ctx, options), "STREAM", True) is not False


def _streams_beside_a_tier(p, options):
    """Whether the model streams its prompt beside a card's tier with these options — not DeepSeek's conversation a card
    (NN-231), which reads its prompt a chunk at a time with `stream` named; Inkling's only with a tier, so one is given. A
    model that refuses the tier given is asked nothing more: its `stream` is offered as before."""
    try:
        return _streamed(p, MIN_CONTEXT, dict(options, stream=_stream_rows(p), card_experts_gb=TIER_MAX_GB))
    except Refused:
        return True


def _streams_with_a_tier(p, options):
    """Whether the model streams its prompt with these options once a tier is named, though it refuses a stream before
    — a Qwen MoE's, whose ring is the tier's own collection (▶ qwen3_5.py's `_plan`): its tier is sized with the stream
    beside it."""
    try:
        return _streamed(p, MIN_CONTEXT, dict(options, stream=_stream_rows(p), card_experts_gb=TIER_MAX_GB))
    except Refused:
        return False


def _setup(p, ctx, options, takes, grow=False):
    """The fastest setup the card boots with, as (options, context, why); None when none does. `ctx` is the context —
    or, with `grow`, the most it may be: the context then takes what the card holds beside the model up to it, and a
    tier gets what is left only once the context is that whole length. What `options` names of the placement is kept,
    and the rest chosen around it."""
    def sized(opts):
        """The context these options boot with: `ctx`, or with `grow` the most the card holds up to it; None if none."""
        if grow:
            return _most(p, opts, ctx)
        return ctx if p.boots(ctx, opts) else None

    # DeepSeek's experts: on the CPU — in RAM where every layer's fit beside the server's own memory, the spare and
    #   FILES_SHARE (`experts_file.in_ram`'s rule, a layer at a time, less the share the files it reads in place need);
    #   else read from the disk into a cache of what the process may hold (NN-133). ⛳ `MEASURED` (measurements/
    #   2026-10-27_nn133_deepseek_disk_node03.md): on a 16 GB card's room the disk read the prompt 6.7 times as fast as
    #   the file mapped with the same 80 GB and answered 7.0 times as fast. A card's fixed share (`card_experts`) is
    #   copied from RAM at the load, so from the disk it is refused, with what to change (▶ deepseek4.py).
    #   ⭐ The card's share not named, the card's tier is sized below as any family's — from RAM where every layer fits,
    #   inclusive over two sockets (NN-167; ⚖ 2026-11-09 *"let's size it with the autotune"*), a conversation a card's
    #   alike; else fed from the disk's cache (NN-217), one way.
    said = "experts_from" in options
    if "card_experts" in takes and not said:
        whole = p.model(MIN_CONTEXT, dict(options, experts_from="ram"))
        layers, held = len(whole.run_layers), experts_file.limit()
        a_layer = whole.cpu_arena // layers
        # n-gram tables the config puts in RAM take their room before the experts (NN-185)
        table = getattr(whole, "TABLE", None)
        tables = table[2] if table is not None and options.get(table[0]) == "ram" else 0
        room = (held * (1 - FILES_SHARE) - experts_file.own_beside(held, getattr(p.arch, "HOST_OWN", None))
                - experts_file.SPARE - video_ram(p.folder.config, p.video_tokens) - tables)
        n = int(max(0, min(layers, room // a_layer)))
        if "card_experts_gb" in takes and "card_experts_gb" not in options and "card_experts" not in options:
            # the card's tier sized below as any family's: from RAM where every layer fits, else fed from the disk's
            #   cache (NN-217, one socket's or two's) and one way, as any family's from the disk
            options = dict(options, experts_from="ram" if n == layers else "disk")
        else:
            placed = dict(options, experts_from="ram" if n == layers else "disk")
            why = ("the experts on the CPU, in RAM" if n == layers else
                   "the experts on the CPU, read from the disk into a cache in RAM (%d of %d layers' would fit in it)"
                   % (n, layers))
            got = sized(placed)
            return None if got is None else (placed, got, why + " (%.1f GB a layer, %.0f GB this process may hold)"
                                             % (a_layer / 2**30, held / 2**30))
    # a model that refuses its experts on the card beside these options — a Qwen MoE over a group of cards (`num_cards`),
    #   whose experts are the card's by default — is tried with them on the CPU, its cards a tier of them
    if "experts_on" in takes and "experts_on" not in options and int(options.get("tensor_parallel") or 1) > 1 \
            and not _takes_card(p, options):
        options = dict(options, experts_on="cpu")
    # ...as is one that refuses them on the card on one — MiniCPM5, sixteen picks beside a shared expert with no gate,
    #   which the card's words do not take — where it takes them on the CPU
    if "experts_on" in takes and "experts_on" not in options and not _takes_card(p, options) and _takes_cpu(p, options):
        options = dict(options, experts_on="cpu")
    first = p.model(MIN_CONTEXT if grow else ctx, options)
    moe = bool(getattr(first, "MOE", False)) or "experts_on" not in takes and "card_experts_gb" in takes
    if not moe:
        got = sized(options)
        return None if got is None else (options, got, "on the card")
    if options.get("experts_on") == "card":
        got = sized(options)
        return None if got is None else (options, got, "the experts on the card, as the config says")
    # a model that takes none of its experts on the CPU beside these options — Inkling 2 over a group of cards, every
    #   expert a card's share — keeps them on the cards, its context what they hold beside them
    if "experts_on" in takes and "experts_on" not in options and not _takes_cpu(p, options) and _takes_card(p, options):
        placed = dict(options, experts_on="card")
        # the prompt read layer-major on every card of the group, where the model reads it so (Inkling's, ▶ inkling2_tp.lisp
        #   `rows_slice`): STREAM_ROWS a slice, the context sized beside it — the chunks' where it leaves no room for one
        streamed = ""
        if "stream" in takes and "stream" not in options and _streams(p, placed) \
                and _streamed(p, MIN_CONTEXT, dict(placed, stream=_stream_rows(p))):
            placed["stream"], streamed = _stream_rows(p), ", the prompt read layer-major on every card %d rows a slice" % _stream_rows(p)
        got = sized(placed)
        if got is None and streamed:
            del placed["stream"]
            streamed, got = "", sized(placed)
        return None if got is None else (placed, got, "the experts on the cards, a share each: the CPU takes none of them "
                                                      "over a group" + streamed)
    cpu = dict(options, experts_on="cpu") if "experts_on" in takes else dict(options)
    need = p.model(MIN_CONTEXT, dict(cpu, experts_from="ram")).cpu_arena
    held = experts_file.limit()
    gb = "%.0f GB of experts, %.0f GB this process may hold" % (need / 2**30, held / 2**30)
    # ⚖ 2026-11-26 THE THREE SETUPS: *"experts on gpu is the fully resident, experts on ram is the inclusive setup and
    #   experts on disk is the exclusive setup. the default keeps the experts on gpu when it is a dense model or it is a moe
    #   that fits the whole context, otherwise it tries to see if all the experts fit in ram and if so it does the inclusive
    #   setup and if that does not work it reads from disk"* — the experts on the card where it boots with them beside the
    #   whole context (the number asked, or with `grow` the model's length); else in RAM where they fit, the card a tier
    #   of them; else read from the disk, the card a tier fed one way (▶ below)
    if ("experts_on" in takes and "experts_on" not in options and "experts_from" not in options
            and "card_experts_gb" not in options and _takes_card(p, options)
            and p.boots(ctx, dict(options, experts_on="card"))):
        return dict(options, experts_on="card"), ctx, "the experts on the card, the whole context beside them (%s)" % gb
    if "experts_from" in options:
        source, gb = options["experts_from"], gb + ("; where from, as the config says" if said else "")
        # ⚠ RAM NAMED WHERE IT DOES NOT FIT IS SAID IN THE SETUP'S LINE, NOT REFUSED: a config naming 'ram' is kept, so a
        #   machine too small for its experts is stopped by the system at the load without a word (⚖ 2026-12-03 "maybe add
        #   the boot memory checker fix that the precision raised"; measurements/2026-12-02_cpu_pool_spares_precision.md ⑤:
        #   Inkling 2 Mini's 11.44 GiB of experts in RAM peak at 12.5 GB and run in a 13 GiB cgroup, `REASONED` a cap under
        #   that kills the load). `auto`'s own reckoning (`in_ram`); said here, where the config's word is kept, and not
        #   where a model is built to be sized — the search builds them with 'ram' at every boot
        if source == "ram" and not experts_file.in_ram(need, held, video_ram(p.folder.config, p.video_tokens),
                                                       getattr(p.arch, "HOST_OWN", None)):
            gb += ("; ⚠ they do not fit in what this process may hold beside its own memory: the system may stop the load "
                   "(experts_from 'auto' reads them from the disk)")
    else:
        # where the experts live: RAM when they fit in what this process may hold, beside its own memory and the spare
        source = "ram" if experts_file.in_ram(need, held, video_ram(p.folder.config, p.video_tokens),
                                              getattr(p.arch, "HOST_OWN", None)) else "disk"
    cpu["experts_from"] = source
    # ⭐ THE INTEGRATED GPU FIRST (⚖ 2026-11-25 *"ideally the igpu on auto should first try to work instead of using the cpu,
    #   so this does not block the server launch"*): where the model gives the CPU worker's part to an integrated GPU beside
    #   the card — `igpu_cpu` auto, the experts in RAM — that setup is tried before any of the CPU's, with no tier on the
    #   card, which an integrated GPU's slots cannot feed (▶ qwen3_5.py, NN-142). Only where it does not boot are the CPU's
    #   tried — and where the processors are no worker (x86_avx2 on a CPU without AVX2) those find none (▶ `boots`).
    # ⭐ ONE CPU WORKER, ITS ARITHMETIC THE FASTER OF THE CORES AND THE INTEGRATED GPU (NN-216, ⚖ 2026-11-25 *"the igpu
    #   becomes a subsetup of the non-avx one … the same cpu code but with the igpu doing the compute"*): the CPU keeps the
    #   memory, the cache, the disk's reads and a tier's copies either way; the integrated GPU, where it is no slower, runs
    #   the experts' products — and the setups after this are the same for both, a card's tier beside it too.
    computing = ""
    integrated = _integrated(p, cpu, options, takes)
    if integrated is not None:
        igpu_options, igpu = integrated
        # ...where its products are no slower than the cores' (▶ PROBE_READINGS above): a token's picks of one layer, timed
        #   on each; a probe that does not run leaves it the integrated GPU's
        shapes = _shapes(p.model(MIN_CONTEXT, igpu_options))
        timed = _against_cores(igpu[0], igpu[1], Machine(silicon=p.silicon).cpu, shapes) if shapes else None
        said = (" (a token's picks of a layer %.2f ms on it, %.2f on the cores)" % (timed[0] * 1e3, timed[1] * 1e3)
                if timed else "")
        if timed and timed[1] < timed[0]:
            p.integrated_note = "the integrated GPU (%s device %d) runs the experts' products slower than the cores%s" % (igpu + (said,))
            p.log("[autotune] %s: the CPU's" % p.integrated_note)
            if "igpu_cpu" not in options:
                cpu["igpu_cpu"] = "no"
        else:
            computing = ", the integrated GPU (%s device %d) computing them in the CPU worker's place%s" % (igpu + (said,))
    # ⭐ FROM THE DISK, A TIER TOO (NN-164; ⚖ 2026-11-08 "yes"): where the family takes a card's tier fed from the disk's
    #   cache — each promotion copied from the slot that cache holds its expert in, a layer's most picked — the tier is
    #   sized as from RAM; a family that refuses one beside these options has none.
    #   `MEASURED` the precision (measurements/2026-11-08_middle_row_tier_from_disk_precision.md), at 32 GB against the
    #   disk alone: a token 1.19× (Flash-Next, 9.5 GB) and 1.20× (the 122B, 6 GB), 1.43× and 1.36× over 700 tokens; the
    #   122B's prompt 1.55×. `MEASURED` node03, 28 cores, auto's 8.5 GB tier on a 16 GB card at 32 GB
    #   (measurements/2026-11-08_disk_tier_auto_node03.md): over 700 tokens 1.39× (Flash-Next) and 1.18× (the 122B), the
    #   122B's prompt 2.0×; over the first 128 tokens after a 2k prompt Flash-Next's tier, still filling, 0.96×
    from_disk = (source == "disk" and "card_experts_gb" in takes and "card_experts_gb" not in options
                 and _tier_from_disk(p, cpu))
    where = "RAM" if source == "ram" else "the disk"
    # a model that takes no tier on the card (▶ `_takes_tier`): the experts the CPU's alone
    tierless = "card_experts_gb" in takes and "card_experts_gb" not in options and not from_disk and not _takes_tier(p, cpu)
    if tierless:
        cpu["card_experts_gb"] = 0
    if (source != "ram" and not from_disk) or "card_experts_gb" not in takes or "card_experts_gb" in options or tierless:
        why = "the experts on the CPU, from the %s (%s)" % ("RAM" if source == "ram" else "disk", gb)
        if tierless:
            why += ", no tier on the card: the model takes none"
        elif "card_experts_gb" in options:
            why += (", %s GB of the card a tier of them, as the config says" % options["card_experts_gb"]
                    if float(options["card_experts_gb"]) else ", no tier on the card, as the config says")
        # GLM's prompt from the disk: more rows a step read each expert for more of them (its chunk reaches past 256) —
        #   not DeepSeek's (`card_experts`, its own option), whose prompt from the disk at 1,024 a step is not measured: its
        #   own chunk is what its rows were measured at. Its buffers at 1,024 are counted now (▶ deepseek4's `_card_census`;
        #   before it, a 5.5 GB tier with chunk 1024 exhausted the pool at the load — `MEASURED` the precision, 4509a07e,
        #   and node03, measurements/2026-11-26_nn218_trial_buffers_node03.md)
        if source == "disk" and "experts_on" not in takes and "chunk" in takes and "chunk" not in options and "card_experts" not in takes:
            got = sized(dict(cpu, chunk=DISK_CHUNK))
            if got is not None:
                return dict(cpu, chunk=DISK_CHUNK), got, why + ", the prompt %d positions a step" % DISK_CHUNK + computing
        got = sized(cpu)
        return None if got is None else (cpu, got, why + computing)
    streamed = ""
    if "stream" in takes and "stream" not in options and cpu.get("experts_on", "cpu") == "cpu" and _streams(p, cpu) \
            and _streams_beside_a_tier(p, cpu):
        cpu["stream"], streamed = _stream_rows(p), ", the prompt's experts streamed onto the card %d rows a slice" % _stream_rows(p)
    # ⭐ A STREAM BESIDE A NAMED TIER (⚖ 2026-11-30 the architect, of a llama.cpp prompt on an 8 GB card over PCIe 3.0 at
    #   2,384 positions/s: *"maybe we should try a3b and see how far off we are right now"*): a model whose stream is the
    #   tier's own collection (a Qwen MoE's) refuses `stream` above, so it is offered one with its tier, sized beside it.
    #   `MEASURED` node03, the 35B with a 10 GB tier on a 16 GB MI50 (measurements/2026-11-30_a3b_prompt_node03.md):
    #   4,096 positions at 473.6 a second streamed against 253.0, 16,384 at 187.6 against 137.4, the answers' rates alike
    beside = ""
    if "stream" in takes and "stream" not in options and not streamed and cpu.get("experts_on", "cpu") == "cpu" \
            and _streams_with_a_tier(p, cpu):
        beside = ", the prompt's experts streamed onto the card %d rows a slice" % _stream_rows(p)
    chunked = ""
    if from_disk and "experts_on" not in takes and "chunk" in takes and "chunk" not in options and "card_experts" not in takes \
            and sized(dict(cpu, chunk=DISK_CHUNK)) is not None:
        cpu["chunk"], chunked = DISK_CHUNK, ", the prompt %d positions a step" % DISK_CHUNK
    got = sized(cpu)
    if got is None and streamed:                    # no room for the slice beside the least it takes: the CPU's prompt
        del cpu["stream"]
        streamed, got = "", sized(cpu)
    if got is None:
        return None
    chunked += streamed

    def prompt_slot(opts):
        """The card's slot for the prompt — the least tier the model takes, a slot a layer — and the most context beside
        it, as (options, context, what it adds to the why); None where the context is the config's, where the model takes
        no tier, or where not even MIN_CONTEXT boots beside the slot. ⚖ 2026-12-13 the architect: *"i think we should
        pretty much always add the prefill slot for the card, and then calculate the context otherwise the user
        experience is agony"* · *"i'd much rather have a bit less context than super slow prefill"* — `MEASURED` the
        Precision, DeepSeek on a 16 GB 5060 Ti from the disk (measurements/2026-12-13_v300_rows_precision.md): with no
        tier beside the whole length its 100k prompt had not finished after 1 h 35 min; v1.9.0's 2 GB tier read it in
        36 min."""
        if not grow or not _takes_tier(p, opts):
            return None
        least = getattr(p.model(ctx, dict(opts, card_experts_gb=TIER_MAX_GB)), "TIER_LEAST", 0)
        slotted = dict(opts, card_experts_gb=max(STEP_GB, -(-least // int(STEP_GB * 2**30)) * STEP_GB))
        if beside:
            most = _most(p, dict(slotted, stream=_stream_rows(p)), ctx)
            if most is not None:
                return dict(slotted, stream=_stream_rows(p)), most, beside
        most = _most(p, slotted, ctx)
        return None if most is None else (slotted, most, "")

    def slot_why(slotted, added):
        return ("the experts on the CPU from %s (%s), %g GB of the card a tier of them, the least it takes%s: the prompt's "
                "slot first, the context the rest%s" % (where, gb, slotted["card_experts_gb"],
                                                        ", fed from the disk's cache in RAM" if from_disk else "",
                                                        chunked + added) + computing)

    if got < ctx:
        # the whole length does not fit beside the model: a tier lent the cache's unreached rows keeps the least it takes
        #   and the context the rest, so a short conversation has the card's free memory for its experts and a long one
        #   its cache; a tier not lent any leaves the card to the context
        least = _least(p, ctx, cpu)
        most = _most(p, dict(cpu, card_experts_gb=least), ctx) if least else None
        if most is not None:
            lent = dict(cpu, card_experts_gb=least)
            if beside:
                most_streamed = _most(p, dict(lent, stream=_stream_rows(p)), ctx)
                if most_streamed is not None:
                    lent["stream"], most, chunked = _stream_rows(p), most_streamed, chunked + beside
            return (lent, most, "the experts on the CPU from %s (%s), a tier of %g GB of its own lent the cache's rows a "
                    "conversation has not reached%s" % (where, gb, least, chunked) + computing)
        slot = prompt_slot(cpu)
        if slot is not None:
            return slot[0], slot[1], slot_why(slot[0], slot[2])
        if streamed and not _streamed(p, got, cpu):
            # a model that streams its prompt through the card's tier only (Inkling's) has none to stream through here
            del cpu["stream"]
            chunked = chunked[:-len(streamed)]
        return cpu, got, "the experts on the CPU from %s (%s), no tier: the context has the card%s" % (where, gb, chunked) + computing
    # the context whole: the largest tier the card boots with beside it, the margin held, in steps of STEP_GB
    #   — none under the least the model takes (a slot a MoE layer, its `TIER_LEAST`), which it refuses
    def largest_tier(opts):
        least = getattr(p.model(ctx, dict(opts, card_experts_gb=TIER_MAX_GB)), "TIER_LEAST", 0)
        lo, hi = 0, int(TIER_MAX_GB / STEP_GB)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if mid * STEP_GB * 2**30 >= least and p.boots(ctx, dict(opts, card_experts_gb=mid * STEP_GB)):
                lo = mid
            else:
                hi = mid
        return lo * STEP_GB
    tier = largest_tier(dict(cpu, stream=_stream_rows(p))) if beside else 0
    if tier:
        cpu["stream"], chunked = _stream_rows(p), chunked + beside
    else:
        tier = largest_tier(cpu)
    if not tier:
        slot = prompt_slot(cpu)
        if slot is not None:
            return slot[0], slot[1], slot_why(slot[0], slot[2])
        return cpu, ctx, "the experts on the CPU from %s (%s), no room on the card for a tier%s" % (where, gb, chunked) + computing
    cpu["card_experts_gb"] = tier
    why = "the experts on the CPU from %s (%s), %g GB of the card a tier of them%s" % (
        where, gb, tier, ", fed from the disk's cache in RAM" if from_disk else "") + chunked
    return cpu, ctx, why + computing
