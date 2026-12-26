"""THE PROGRAM'S BOOT — a model stood up by its own Lisp program, from a start that hands it the pack (v4 part 3, M2).

⚖ 2026-12-14 the architect (BACKLOG_DETAILS.md §NN-294): *"the python should leave you the blob of freemem and then a
chunk of memory and a couple of lisp function should do the standing up of the engine"*. The boot's sections still come
from the family's plan (the pools are carved at the boot until M4 carves them from regions), and the budgets from
`Machine.boot`; what this start hands the program besides is the pack itself, as values it can read without a reader of
JSON or of pickles (the audit's V3):

  PACK_LAYER_FILES       a node array, a layer's `weights.bin` open at its layer's number (`sys__file__open`'s handles,
                         through the system's cache), PACK_LAYER_FILE_COUNT cells
  PACK_GLOBAL_FILE       the file the global records' arrays lie in: `global.bin` beside `global.json`, else `global.pkl`
  PACK_RECORD_NAMES      the records' names of the layers the machine runs, each once, sorted by the pack's own names, as
                         quoted names with `_` for `.`, PACK_RECORD_COUNT of them
  record__<layer>__<name> · record__global__<name>
                         a record a node array — (data_at data_bytes lut_at lut_bytes bits rows columns row_bytes): its
                         codes' span and its scales' in its file, its width and its shape; a plane with no scales
                         (`__signs__`) its bytes as the codes, 0 for the rest

A program builds a record's name from parts (`sys__string__concatenate`) and reads it (`sys__string__to_verb`); the
procedures every family's load program shares are lisp/load_base.lisp's, read before it. Every
value is a number the pack's own records say: no address, and no byte of a weight, crosses here — the program reads
them from the files into the memory it carves.
"""
import os
import pickletools
import struct

from .model_folder import NL, Refused

RECORD_CELLS = 8                          # data_at data_bytes lut_at lut_bytes bits rows columns row_bytes
_BYTES_OPS = {"BINBYTES": 4, "BINBYTES8": 8, "SHORT_BINBYTES": 1, "BYTEARRAY8": 8}   # an op's length field, in bytes


def lisp_name(name):
    """A record's name as a program spells it: `.` becomes `_`."""
    return name.replace(".", "_")


def pickle_spans(path):
    """[(offset, bytes)] of every run of raw bytes a pickle holds, in its order: where an array pickled as its bytes
    lies in the file. Read by walking the pickle's operations, nothing in it run: an operation's argument read as
    `pickletools` reads it, but a run of raw bytes passed over unread — its length read, its bytes seeked past.
    ⛳ MEASURED (the M4 records, the 27B's global.pkl of 3 GB): `pickletools.genops`, which reads every run into memory,
    took 1.85 s of the program's boot."""
    spans = []
    with open(path, "rb") as f:
        while True:
            code = f.read(1)
            if not code:
                break
            op = pickletools.code2op.get(code.decode("latin-1"))
            if op is None:
                raise Refused("%s: an operation no pickle has at byte %d" % (path, f.tell() - 1))
            width = _BYTES_OPS.get(op.name)
            if width is not None:
                length = int.from_bytes(f.read(width), "little")
                spans.append((f.tell(), length))
                f.seek(length, os.SEEK_CUR)
            elif op.arg is not None:
                op.arg.reader(f)
            if op.name == "STOP":
                break
    return spans


def global_spans(folder, records):
    """{(record, field): (offset, bytes)} — where each array of the global records lies in the file the program reads
    them from (▶ `global_file`): the offsets `global.json` names, or, in a pickle, the run of bytes that is the array's,
    found in the pickle's order and proven the same bytes."""
    js = os.path.join(folder, "global.json")
    found = {}
    if os.path.exists(js):
        import json
        head = json.load(open(js))["records"]
        for name, record in head.items():
            for field, value in (record.items() if isinstance(record, dict) else ()):
                if isinstance(value, dict) and NL.ARRAY in value:
                    a = value[NL.ARRAY]
                    n = 1
                    for d in a["shape"]:
                        n *= d
                    import numpy as np
                    found[(name, field)] = (a["offset"], n * np.dtype(a["dtype"]).itemsize)
                elif isinstance(value, dict) and NL.BYTES in value:
                    found[(name, field)] = (value[NL.BYTES]["offset"], value[NL.BYTES]["bytes"])
        return found
    import mmap
    import numpy as np
    path = os.path.join(folder, "global.pkl")
    spans, at = pickle_spans(path), 0
    # ⛳ the bytes compared where they lie, the file mapped and each array seen as its bytes — no copy of either
    #   (`MEASURED`, the M4 records: reading each candidate span and the array's `tobytes` took 4.2 s of the 27B's boot)
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        for name, record in records.items():
            for field, value in (record.items() if isinstance(record, dict) else ()):
                if hasattr(value, "tobytes"):
                    raw = np.ascontiguousarray(value).reshape(-1).view(np.uint8)
                elif isinstance(value, (bytes, bytearray)):
                    raw = np.frombuffer(value, dtype=np.uint8)
                else:
                    continue
                while at < len(spans):
                    offset, n = spans[at]
                    at += 1
                    if n == raw.size and np.array_equal(np.frombuffer(mapped, dtype=np.uint8, count=n, offset=offset), raw):
                        found[(name, field)] = (offset, n)
                        break
                else:
                    raise Refused("%s: the bytes of %s's %s are not where the pickle's order puts them" % (path, name, field))
    return found


def global_file(folder):
    """The file the global records' arrays lie in."""
    return os.path.join(folder, "global.bin" if os.path.exists(os.path.join(folder, "global.json")) else "global.pkl")


def start(m, folder, bundle, layers, records, options):
    """The pack handed to the program on machine `m` (▶ the module's text): `bundle` the pack's layers, `layers` the
    layers this machine runs, `records` the global records as `read_records` answers them, `options` the boot's options as
    the family resolved them — bound as the dictionary OPTIONS, beside the pack's config.json open as PACK_CONFIG_FILE,
    which the program reads itself (NN-327, ▶ lisp/load_base.lisp `read_config`). Answers the handles opened: the program
    closes them once it has read what it needs."""
    handles = []

    def open_file(path):
        kind, handle = m.run("(sys__file__open '%s #t)" % path)      # through the system's cache, as Python's reads
        if kind != m.K["sys__value_int"]:
            raise Refused("%s would not open for the program" % path)
        handles.append(handle)
        return handle

    m.array("PACK_LAYER_FILES", [open_file(os.path.join(bundle.layer_dir(l), bundle.manifest["layout"]["weights_bin"]))
                                 if l in layers else 0 for l in range(max(layers) + 1)])
    m.bind_values({"PACK_GLOBAL_FILE": open_file(global_file(folder)), "PACK_LAYER_FILE_COUNT": max(layers) + 1,
                   "PACK_CONFIG_FILE": open_file(os.path.join(folder, "config.json"))})
    m.dictionary("OPTIONS", options)
    names = sorted({n for l in layers for n in bundle.names(l)})
    m.array("PACK_RECORD_NAMES", ["'%s" % lisp_name(n) for n in names])
    m.bind_values({"PACK_RECORD_COUNT": len(names)})
    # ⭐ A LAYER'S RECORDS ONE NODE ARRAY, `records__<layer>`, a cell a name of PACK_RECORD_NAMES (0 where the layer has
    #   none): a name a layer would spend a name of the environment's numbered width each (the 35B's 40 layers some 800),
    #   and the model's own names, read after them, would be past it — looked up by their spelling (MEASURED: the 35B's
    #   decode 2.5 % slower through the program's boot, the record of M4's third run)
    experts = {}
    place = {n: i for i, n in enumerate(names)}
    for l in layers:
        cells = ["0"] * len(names)
        for n in bundle.names(l):
            r = bundle.record(l, n)
            try:
                (d_at, d_n), (l_at, l_n) = r.data_span(), r.lut_span()
            except NL.Refused:
                # a routed layer's experts, one record each: the CPU worker's, not the program's — but their shape is
                #   what the program sizes its tier's slots by: every expert's rows and a row's bytes, the first layer's
                experts.setdefault("experts__%s" % lisp_name(n), [r.rows, r.row_bytes])
                continue
            cells[place[n]] = "(sys__node_array__of %s)" % " ".join(str(v) for v in
                                                                    (d_at, d_n, l_at, l_n, r.d, r.rows, r.cols, r.row_bytes))
        m.array("records__%d" % l, cells)
    _bind_records(m, experts)
    spans, cells = global_spans(folder, records), {}
    for name, record in records.items():
        if not isinstance(record, dict):
            continue
        data = spans.get((name, "vbr_data")) or spans.get((name, "plane"))
        if data is None:
            continue
        lut = spans.get((name, "vbr_lut"), (0, 0))
        shape = [int(record.get(k, 0)) for k in ("d", "rows", "cols", "row_bytes")]
        cells["record__global__%s" % lisp_name(name)] = [data[0], data[1], lut[0], lut[1]] + shape
    _bind_records(m, cells)
    return handles


def _bind_records(m, cells):
    """Each record a node array of its cells, bound by its name — thirty-two to a program."""
    items = sorted(cells.items())
    for at in range(0, len(items), 32):
        m.must("(begin %s #t)" % " ".join("(sys__closure_bindings__add %d '%s (sys__node_array__of %s))"
                                               % (m.env, name, " ".join(str(v) for v in values))
                                               for name, values in items[at:at + 32]), "the pack's records", "sys__value_true")


def agrees(m, expected):
    """The numbers the program read from the pack's config and the options (NN-327, ▶ lisp/load_base.lisp `read_config`)
    against this class's own, `{name: value}` — an int, a float or a truth each; refused where one differs, so a program
    and its class that read a config two ways cannot stand up one model."""
    for name, want in sorted(expected.items()):
        kind, got = m.run("(begin %s)" % name)
        if isinstance(want, bool):
            same = kind == m.K["sys__value_true" if want else "sys__value_false"]
        elif isinstance(want, float):
            bits = struct.unpack("<Q", struct.pack("<d", want))[0]
            same = kind == m.K["sys__value_float"] and (got == want if isinstance(got, float) else got == bits)
        else:
            same = kind == m.K["sys__value_int"] and got == int(want)
        if not same:
            raise Refused("the program read %s as %r (kind %r) from the pack's config and options, the boot %r"
                          % (name, got, kind, want))

