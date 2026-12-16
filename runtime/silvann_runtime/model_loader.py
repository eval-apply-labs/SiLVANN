"""A MODEL'S OWN LOADER — `silvann_model_loader.py`, a file of the model's program folder.

⚖ 2026-12-09 the architect: *"i am the one shipping the packs, so i can accept the loader with option 1. to make it
clean i'd make import silvann_model_loader.py, so the python import shim would be minimal and anything big would be
immediately suspicious"*. A model is a program it carries; the Python that makes what the program reads — the
collections, the load, the buffers, the tables, the names — travels with it too: the folder the boot reads the Lisp
from (`lisp/dev/`, `lisp/v<X.Y.Z>/`, ▶ `model_folder.program_dir`) may hold `silvann_model_loader.py`, and a model whose
type the engine has no class for is stood up by the class that file defines. So a new model is a pack published, with
no release of the engine.

The file is a module of this package: it imports the runtime as a family's own file does (`from .model_folder import
…`), and names two things — `ARCHITECTURES`, the model types it stands up, and `FAMILY`, their class.

⛔ IT IS CODE, RUN AS THE PERSON WHO BOOTS THE MODEL, SO THAT PERSON IS ASKED FIRST. ⚖ 2026-12-09 the architect, of
running only the loaders of the packs the engine lists: *"i'm thinking no, we shouuld generate a warning "this model is
not recognised, do you really want to execute its python initializer?" and a link to show code"*. A loader runs only
  · for a model type the engine has no class of its own for — a type it has is stood up by its class, the file unread;
  · once the person has said yes to THAT file: its SHA-256 kept beside the model folder (`ALLOWED`, in the folder's
    parent — where a pack, which writes inside its own folder, cannot put it). A file that changed is asked about again.
The bytes that were hashed are the bytes run. Who asks: the server at its terminal (or its `--run-model-loader`), the
UI before it starts a server (`silvann_core.py loader-status`, `loader-allow`), `scripts/model_lisp.py` for the loader
it puts there from this tree. A boot that finds one nobody said yes to is refused with `QUESTION` and the file to read.
"""
import hashlib
import json
import os
import sys
import types

from .model_folder import Refused, program_dir

LOADER = "silvann_model_loader.py"
ALLOWED = ".silvann_model_loaders.json"             # beside the model folders: {a folder's name: its loader's SHA-256}
QUESTION = "This model is not recognised: do you really want to execute its Python initializer?"
_READ = {}                                          # a loader's bytes run once: {their SHA-256: the module}
_ENTERED = set()                                    # the model types a loader stands up in this process


def loader_file(path):
    """The loader the model folder at `path` carries for this engine, or None."""
    held = program_dir(os.path.join(os.path.abspath(path), "lisp"))
    file = os.path.join(held, LOADER) if held is not None else None
    return file if file is not None and os.path.isfile(file) else None


def _kept(path):
    return os.path.join(os.path.dirname(os.path.abspath(path).rstrip(os.sep)), ALLOWED)


def _name(path):
    return os.path.basename(os.path.abspath(path).rstrip(os.sep))


def status(path, source=None):
    """What stands between the model folder at `path` and its own loader: None where it carries none or the engine has
    a class of its own for its model type; else {"file", "sha256", "architecture", "allowed": whether the person said
    yes to these bytes}. `source`: the file's bytes, where the caller holds them."""
    file = loader_file(path)
    if file is None:
        return None
    try:
        whole = json.load(open(os.path.join(os.path.abspath(path), "config.json")))
    except (OSError, ValueError):
        return None
    architecture = whole.get("text_config", whole).get("model_type", "")
    from . import ARCHITECTURES, HELD
    if (architecture in ARCHITECTURES or architecture in HELD) and architecture not in _ENTERED:
        return None
    if source is None:
        source = open(file, "rb").read()
    sha = hashlib.sha256(source).hexdigest()
    try:
        kept = json.load(open(_kept(path)))
    except (OSError, ValueError):
        kept = {}
    return {"file": file, "sha256": sha, "architecture": architecture, "allowed": kept.get(_name(path)) == sha}


def allow(path, sha256):
    """The person's yes to the loader of the model folder at `path` whose bytes hash to `sha256` — the hash they were
    shown; refused where the file is no longer those bytes."""
    now = status(path)
    if now is None:
        raise Refused("%s has no loader of its own to allow" % path)
    if now["sha256"] != sha256:
        raise Refused("%s changed since it was shown (now %s): read it again" % (now["file"], now["sha256"][:12]))
    try:
        kept = json.load(open(_kept(path)))
    except (OSError, ValueError):
        kept = {}
    kept[_name(path)] = sha256
    with open(_kept(path) + ".new", "w") as f:
        f.write(json.dumps(kept, indent=1, sort_keys=True) + "\n")
    os.replace(_kept(path) + ".new", _kept(path))


def unconfirmed(path):
    """The refusal of a boot whose folder carries a loader nobody said yes to, or None."""
    now = status(path)
    if now is None or now["allowed"]:
        return None
    return Refused("%s Read it first: %s (SHA-256 %s). To run it: start the model from the UI or from a terminal, which "
                   "ask; or `start_silvann_server.py --run-model-loader`" % (QUESTION, now["file"], now["sha256"][:12]))


def run(file, source, sha256):
    """The module the loader's bytes define, run as one of this package's; refused where it does not name its
    architectures and their class."""
    if sha256 not in _READ:
        name = "%s.silvann_model_loader_%s" % (__package__, sha256[:12])
        module = types.ModuleType(name)
        module.__file__, module.__package__ = file, __package__
        sys.modules[name] = module
        try:
            exec(compile(source, file, "exec"), module.__dict__)             # noqa: S102 — the person said yes to these bytes
        except BaseException:
            del sys.modules[name]
            raise
        family, architectures = getattr(module, "FAMILY", None), getattr(module, "ARCHITECTURES", None)
        if not isinstance(family, type) or not isinstance(architectures, (tuple, list)) or not architectures:
            del sys.modules[name]
            raise Refused("%s names no FAMILY, a class, and ARCHITECTURES, the model types it stands up" % file)
        _READ[sha256] = module
    return _READ[sha256]


def read(file):
    """The module of a loader file the caller answers for — a tree's own `loaders/<family>.py`, read by its tools."""
    source = open(file, "rb").read()
    return run(file, source, hashlib.sha256(source).hexdigest())


def register(path):
    """The model folder's own loader — where it carries one, the engine has no class for its model type and the person
    said yes to the file — run, and its class entered in `ARCHITECTURES` for the model types it names. Answers the
    class, or None: no loader, a type of the engine's own, or a file nobody said yes to (▶ `unconfirmed`)."""
    file = loader_file(path)
    if file is None:
        return None
    source = open(file, "rb").read()
    now = status(path, source)
    if now is None or not now["allowed"]:
        return None
    module = run(file, source, now["sha256"])
    from . import ARCHITECTURES
    for architecture in module.ARCHITECTURES:
        ARCHITECTURES[architecture] = module.FAMILY
        _ENTERED.add(architecture)
    return module.FAMILY


def source(architecture, sources):
    """The file among `sources`' (a tree's `loaders/`) whose loader stands up `architecture`, or None: each file's
    `ARCHITECTURES = (...)` line read as text, nothing run."""
    import ast
    if not os.path.isdir(sources):
        return None
    for name in sorted(os.listdir(sources)):
        if not name.endswith(".py"):
            continue
        for node in ast.parse(open(os.path.join(sources, name), encoding="utf-8").read()).body:
            if (isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "ARCHITECTURES" for t in node.targets)
                    and architecture in ast.literal_eval(node.value)):
                return os.path.join(sources, name)
    return None
