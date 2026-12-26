"""THE ENGINE'S ENTRY — the engine stood up from Python through one door: `boot` it, `load` a model folder on it by the
init script, and speak to its environment at a REPL (▶ main/silvann_base_repl.py `--model`).

⚖ 2026-12-08 NN-263, the architect: *"it starts in python, opens up a repl and we just need a tidy python entrypoint/abi
for the engine management, and the whole thing collapses. you get your python init script to load the weights and
whatever and then you can speak to the stateful api via the repl you did spin up"*.

    engine = Engine()                         the silicon family chosen (a card's where one is present), nothing booted
    engine.boot()                             the language alone, with no pools: the base REPL's machine
    engine.boot(sections, workers, bindings)  the machine carved as the sections ask: nn's pools, a model's plan
    model = engine.load(folder, max_context=4096, **settings)
                                              the init script run over the folder: it plans, boots, loads
                                              the weights, binds its names and defines its program; the model answered
    engine.run("(begin (position 1 0) (head))")   a form in the engine's one environment: (kind, value)
    engine.shutdown()

⭐ AN ENGINE IS ONE MACHINE'S LIFE: its family chosen, booted once, spoken to, shut down. The pools are carved at the boot
and no verb makes one later, so a model's plan comes before the boot and a second model is a second engine.

⭐ THE INIT SCRIPT IS ONE, every model's: `init` below (⚖ 2026-12-09 the architect: *"ok it stays in the runtime but does
it need to be one per arch? ... we could have a single init script that reads the pack.json instead of having one per
model"*). The folder's config.json names its model type, and `ARCHITECTURES` the class that stands it up; the script
then runs the same steps on every class (`STEPS`): it plans from the folder (the class's own constructor — the shapes,
the collections, the boot's sections, and the refusals), boots the engine with what it planned, loads the weights into
the collections, makes the buffers and tables, binds the names the program is written against, defines the program
from the folder's lisp/ (`program`), and runs what reads the program once it stands. The numbers come from the folder;
what a family's model is made of — which tensors it has and where each goes, the state each layer carries, the names
its program reads, the plan's rules — is its class's code (▶ mistral3.py, qwen3_5.py). What every model shares is this
module's: the folder read, the class found, the retired settings refused, the programs a boot reads rather than
composes (`programs.lisp`, keyed as `open_model` keys it, so a file either one writes the other reads), and the machine
shut down when a load is refused.
"""
import inspect
import json
import os

from .machine import Machine
from . import family_base
from .model_folder import ModelFolder, Refused, retired_options


# ⭐ THE STEPS A FAMILY'S CLASS ANSWERS for `init`, in the order it runs them (`_procedures` the program's files)
STEPS = ("device_params", "workers", "load_by_card", "load_weights", "load_buffers", "load_names", "_procedures",
         "load_after_program")


def family_of(architecture):
    """The class a model of `architecture` stands up as. Refused for a family v4 holds out of the build, one with no
    runtime, and one whose class does not answer `init`'s steps yet."""
    from . import ARCHITECTURES, HELD
    family = ARCHITECTURES.get(architecture)
    if family is None and architecture in HELD:
        raise Refused("v4 holds the %r family out of the build: nn's composites generate the model families" % architecture)
    if family is None:
        raise Refused("no runtime for a %r model" % architecture)
    missing = [step for step in STEPS if not callable(getattr(family, step, None))]
    if missing:
        raise Refused("the %r family's class (%s.py, %s) does not answer the init script's steps yet (%s): `open_model` "
                      "stands it up" % (architecture, family.__module__.split(".")[-1], family.__name__, ", ".join(missing)))
    return family


def init(engine, folder, family, progress=None, **settings):
    """⭐ THE INIT SCRIPT: the model folder stood up on `engine` as `family`, a step at a time; answers the model, whose
    `step`, `prefill` and `logits` run its program's forms. `settings` are the class's own."""
    model = family(folder, engine.machine, **settings)          # the plan from the folder, and what it refuses
    engine.machine.file_roots = family_base.file_roots(folder, model)   # where its program may open and write a file
    engine.boot(model.device_params(), workers=model.workers(), bindings=model.BINDINGS)   # the pools carved as planned
    if model.load_by_card(progress):     # several cards, a group's or a conversation a card's: a pass a card of the steps
        engine.machine.release_deferred()
        return model                     # below, each on its own card (▶ the class's `load_by_card`)
    model.load_weights(progress)         # the collections: the head, the embedding, each layer's matrices, the states' slots
    model.load_buffers(progress)         # the buffers and the verbs' tables; a CPU worker's experts or embedding
    model.load_names()                   # the names the family's lisp/ is written against
    engine.program(model._procedures)    # the family's lisp/ files, read from the folder
    engine.machine.call_load()           # the program's own (load), where it defines one
    model.load_after_program()           # what reads the program once it stands; the pack's files let go
    engine.machine.release_deferred()    # what the load queued on the card, its holds cut once the card is past it
    return model


class Engine:
    """The engine's management: one machine, booted once — with no model, or by the init script over a model folder."""

    def __init__(self, silicon=None):
        """`silicon`: the family the machine stands up on — None the machine's own choice (a card's where a family drives
        one), "cpu" the processors' own and never a card (▶ `Machine`)."""
        self.machine = Machine(silicon=silicon)
        self.model = None                      # what the init script answered
        self.folder = None                     # the model folder it read

    @property
    def silicon(self):
        return self.machine.silicon

    @property
    def booted(self):
        return self.machine.booted

    # ── ① the boot ─────────────────────────────────────────────────────────────────────────────────────────────────────
    def boot(self, sections="", workers=None, bindings=512, heap_mb=None):
        """The machine booted, its pools carved as `sections` asks: one text, the device parameters of the machine's one
        worker (its family's first device); or {worker: text}, a section a worker, `workers` naming each one's (family,
        device). "" boots the language alone, nn's buffers refused. `bindings`: the names the environment holds; `heap_mb`
        the evaluator's heap (▶ machine.HEAP_MB). Then each package's init.lisp is read (▶ `Machine.boot`). Answers the
        engine."""
        if self.machine.booted:
            raise Refused("the engine is booted: its pools are carved once, and another boot is another Engine")
        if isinstance(sections, dict):
            self.machine.boot(sections[0], alloc_mb=heap_mb, workers=workers, worker_params=sections, bindings=bindings)
        else:
            self.machine.boot(sections, alloc_mb=heap_mb, bindings=bindings)
        return self

    # ── ② a model, by the init script ─────────────────────────────────────────────────────────────────────────────────────
    def load(self, path, lora=None, max_context=4096, progress=None, **settings):
        """The model folder at `path` stood up on this engine by the init script, which boots it; answers the model.
        `settings` are its family's own (▶ its class's parameters), checked as `open_model` checks them: a retired
        one refused, `experts_from` read as the runtime's `experts_on`. `progress(done, total)` is called as the layers
        load. A load refused shuts the machine down, so the next engine finds its cards whole."""
        from . import experts_placement, programs_key
        if self.machine.booted:
            raise Refused("the engine is booted: a model stands up an engine of its own")
        folder = ModelFolder(path, lora=lora)
        from . import model_loader
        asked = model_loader.unconfirmed(folder.path)     # a loader of the folder's own nobody said yes to
        if asked is not None:
            raise asked
        family = family_of(folder.architecture)
        retired_options(settings, inspect.signature(family.__init__).parameters)
        settings = experts_placement(family, os.path.basename(folder.path), settings)
        # ⭐ THE PROGRAMS ARE READ, NOT COMPOSED, when the folder's `programs.lisp` was written for this key
        programs = os.path.join(folder.path, "programs.lisp")
        key = programs_key(folder, folder.architecture, max_context, settings, self.machine.silicon)
        self.machine.programs_file = (programs, key)
        try:
            model = init(self, folder, family, progress=progress, max_context=max_context, **settings)
        except BaseException:
            try:
                self.shutdown()
            except Exception:                                 # noqa: BLE001 — the load's own error is the one to raise
                pass
            raise
        if self.machine.read_from is None:
            try:
                self.machine.write_programs(
                    programs, "%s (%s) — the procedures the init script defined over silvann_runtime/%s\n"
                    ";; for max_context %d, options %s, LoRA %s — other settings define other procedures,\n"
                    ";; and a boot with these reads them from here rather than defining them again"
                    % (os.path.basename(folder.path.rstrip(os.sep)), folder.architecture,
                       family.__module__.split(".")[-1] + ".py", max_context, json.dumps(settings, sort_keys=True),
                       folder.lora), key)
            except OSError:
                pass                   # a read-only folder keeps its model; the programs are defined at each boot
        self.model, self.folder = model, folder
        return model

    def program(self, define):
        """A model's program defined: read from the folder's `programs.lisp` where it was written for this setup, else
        `define()` — the family's files of lisp/, read in order (▶ `Machine.load_source`)."""
        self.machine.define_programs(define)

    # ── ③ speaking to it ───────────────────────────────────────────────────────────────────────────────────────────────
    def run(self, text):
        """A form run in the engine's one environment, on its first worker: (kind, value)."""
        return self.machine.run(text)

    def shutdown(self):
        self.machine.shutdown()
