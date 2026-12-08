"""⭐ WHAT A LOAD ASKS A POOL FOR, COUNTED BY RUNNING THE LOAD'S OWN CODE.

A runtime's `device_params` sizes each worker's buffer classes at boot, and nn hands a buffer the smallest class that holds
it — an exhausted class refuses (nn's `getnew`). The setup search's trials boot those params and load nothing, so a count
kept beside the load, by hand, passes every trial and fails the load once a buffer it left out comes: DeepSeek's prompt
chunk of 1,024 — "a 2101248-byte buffer for 'isel14' … the pool is exhausted" at the load, every index source's choices
uncounted (`MEASURED` on the precision and on node03, 2026-11-26: measurements/2026-11-26_nn218_trial_buffers_node03.md;
the census's tree on the precision, 2026-11-27: measurements/2026-11-27_trial_load_buffers_precision.md).
A `Census` stands in for the Machine while the runtime's own buffer code runs on a copy of the model: what it asks for
is what the classes must hold, and the count follows the code.
"""
import copy

CLASSES = ((1 << 20, "attn_out"), (2 << 20, "resid"), (4 << 20, "main"))   # nn's classes up to 4 MB; past them "big"


class Census:
    """A Machine's buffer calls recorded and not made: `sizes` the pool buffers asked for, in bytes — those asked of RAM
    (`ram=True`) in `ram`, which no class of the pool holds. Every other call a buffer's code makes of a Machine answers
    nothing."""

    def __init__(self):
        self.sizes, self.ram, self._at = [], [], 1 << 40

    def buffer(self, nbytes, name, payload=None, ram=False):
        (self.ram if ram else self.sizes).append(int(nbytes))
        at = self._at
        self._at += (int(nbytes) + 8191) // 4096 * 4096          # addresses apart, as the pool's are
        return at

    def vector(self, length, datatype, name, payload=None, ram=False):
        """A vector's buffer: its elements' bytes — tqfp16's halves, an element datatype as fp16's (▶ nn's
        `nn__buffer__zzprivate_take_vector`, which adds a scale only to a TurboQuant width's codes)."""
        nbytes = int(length) * {"fp16": 2, "fp32": 4, "byte": 1, "tqfp16": 2}[datatype]
        return self.buffer(nbytes, name, payload, ram)

    def node_array(self, *args, **kwargs):
        return None

    def table(self, *args, **kwargs):
        return None

    def write(self, *args, **kwargs):
        return None

    def act_as(self, *args, **kwargs):
        return None

    def must(self, *args, **kwargs):
        return None


def of(model, run):
    """The pool buffers `run(twin)` asks for, run on a copy of `model` whose Machine is a census: its containers copied
    one level down, so nothing `run` sets or fills is the model's."""
    twin = copy.copy(model)
    for name, value in list(vars(twin).items()):
        if isinstance(value, (dict, list, set)):
            setattr(twin, name, copy.copy(value))
    twin.m = Census()
    run(twin)
    return twin.m.sizes


def classes(sizes):
    """How many of `sizes` each class takes: {"attn_out": n, "resid": n, "main": n, "big": n} — a buffer the smallest
    that holds it, "big" past 4 MB."""
    out = {name: 0 for _, name in CLASSES}
    out["big"] = 0
    for n in sizes:
        out[next((name for most, name in CLASSES if n <= most), "big")] += 1
    return out
