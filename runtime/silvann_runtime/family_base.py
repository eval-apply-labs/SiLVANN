"""WHAT THE FAMILIES SHARE — the methods and the boot's text that every loader writes the same way.

A family's class takes the mixins whose methods it uses: `Seats` (the conversations a card holds, NN-155), `Planes` (the
integer arrays and the slice's parts), `SocketNames` (a socket's and a group card's names) and `Lending` (a card's cache
rows lent to its tier). A family that answers one of these methods otherwise keeps its own, which comes first in its MRO.
The functions are the boot's sections' common lines (▶ `Machine.boot`) and the decodes every loader makes of the pack's
global records.
"""
import contextlib
import os
import re
import threading

import numpy as np

from . import expert_tier
from .model_folder import Refused

CARD = 0                  # the card whose worker runs the host's programs


def _half(a):
    return np.asarray(a, dtype="<f2").tobytes()


def file_roots(folder, model):
    """The folders `model`'s program may open and write a file under (▶ `Machine.file_roots`, the engine's
    `sys__file__open` and `sys__file__write`): the model folder, and each experts' folder a boot names outside it
    (`experts_dir`, one or a list a socket) — made here where it is not there yet, since the engine resolves its folders
    once, at the boot, and the experts' file is written into it after."""
    roots = [folder.path]
    inside = os.path.join(os.path.realpath(folder.path), "")
    named = getattr(model, "experts_dir", None)
    for directory in (named if isinstance(named, (list, tuple)) else [named] if named else []):
        if os.path.join(os.path.realpath(directory), "").startswith(inside) or directory in roots:
            continue
        os.makedirs(directory, exist_ok=True)
        roots.append(directory)
    return roots


def rotation_signs(global_):
    """The rotation's sign plane (`__signs__`, a bit a sign) as ±1 in float64, the first 512 the rotation's own."""
    return 1.0 - 2.0 * np.unpackbits(np.frombuffer(global_["__signs__"]["plane"], dtype=np.uint8),
                                     bitorder="little").astype(np.float64)


def expert_type(t, up_bytes, down_bytes, slots):
    """A collection's lines in a boot section: type `t`'s slot halves and its slots."""
    return ("nn__expert__type%d__up_bytes:%d\nnn__expert__type%d__down_bytes:%d\nnn__expert__type%d__slots:%d\n"
            % (t, up_bytes, t, down_bytes, t, slots))


def layer_lines(full, deltanet, kinds):
    """The lines every section carries: the cartridges nn asks of each (one token, 64 bytes), the KV cache's layers by
    kind — `full` attention layers, `deltanet` recurrent ones — and the layers' kinds, a letter a layer."""
    return ("nn__cartridge_sink__tokens:1\nnn__cartridge_sink__bytes_per_token_layer:64\n"
            "nn__cartridge_tq4__tokens:1\nnn__cartridge_tq4__bytes_per_token_layer:64\n"
            "nn__cartridge_tq6__tokens:1\nnn__cartridge_tq6__bytes_per_token_layer:64\n"
            "nn__cartridge_fp32__tokens:1\nnn__cartridge_fp32__bytes_per_token_layer:64\n"
            "nn__model__kv_cache_layers_fullattn:%d\nnn__model__kv_cache_layers_deltanet:%d\n"
            "nn__conversation__text_size_kb:4\nnn__deltanet_state__bytes_per_layer:64\n"
            "nn__model__layer_types:%s\n" % (full, deltanet, kinds))


# nn's buffer classes in their id order (▶ nn's NN__BUFFER_CLASS_LIST and NN__BUFFER_RAM_CLASS_LIST): the card's five, the
# RAM three
BUFFER_CLASSES = ("resid", "main", "attn_out", "logits", "partials", "result", "experts", "table")
_CLASS_LINE = re.compile(r"nn__(ram_)?buffer_([a-z_]+?)__(size_bytes|qty):(\d+)$")


def program_classes(section):
    """A device section's buffer classes taken out of it, for a program that makes its own over regions (`boot` "program",
    v4 part 3 M4; ⚖ 2026-12-23 *"the buffer classes can exist if they are created from lisp"*): the section naming none,
    and each class's bytes and count in nn's order, 0 for one the section did not name — the plan's, PLAN_CLASS_BYTES and
    PLAN_CLASS_COUNTS, which the load program checks the classes it works out itself against while this plan stands beside
    it (▶ lisp/load_base.lisp `classes_planned`)."""
    sizes, counts, kept = [0] * len(BUFFER_CLASSES), [0] * len(BUFFER_CLASSES), []
    for line in section.splitlines(True):
        found = _CLASS_LINE.match(line.strip())
        if found is None:
            kept.append(line)
            continue
        ram, name, field, value = found.groups()
        if name not in BUFFER_CLASSES or (name in BUFFER_CLASSES[5:]) != bool(ram):
            raise Refused("%s names no buffer class of nn's" % line.strip())
        (sizes if field == "size_bytes" else counts)[BUFFER_CLASSES.index(name)] = int(value)
    return "".join(kept), {"PLAN_CLASS_BYTES": sizes, "PLAN_CLASS_COUNTS": counts}


_COLLECTION_LINE = re.compile(r"nn__expert__type(\d+)__(up_bytes|down_bytes|slots|lendable|anchored):(\d+)$")


def program_element_cache(section):
    """A device section's element cache taken out of it, for a program that makes its own over a region (`boot` "program",
    v4 part 3 M4): the section naming no arena and no collection, and the plan's cache bytes (PLAN_CACHE_BYTES) and
    collections in type order, each `(up_bytes down_bytes slots lendable anchored)` (PLAN_COLLECTIONS,
    PLAN_COLLECTION_COUNT) — what the load program checks the collections it works out itself against while Python's
    boot stands beside it (▶ lisp/load_base.lisp `collections_planned`)."""
    arena, types, cells, kept = 0, 0, {}, []
    for line in section.splitlines(True):
        text = line.strip()
        if text.startswith("nn__expert_cache_l1__size_mb:"):
            arena = int(text.split(":", 1)[1]) << 20
        elif text.startswith("nn__expert__types:"):
            types = int(text.split(":", 1)[1])
        elif _COLLECTION_LINE.match(text):
            found = _COLLECTION_LINE.match(text)
            cells.setdefault(int(found.group(1)), {})[found.group(2)] = int(found.group(3))
        else:
            kept.append(line)
    if sorted(cells) != list(range(types)):
        raise Refused("the section's collections are not types 0 to %d" % (types - 1))
    collections = ["(sys__node_array__of %d %d %d %d %d)" % (c["up_bytes"], c["down_bytes"], c["slots"], c.get("lendable", 0),
                                                            c.get("anchored", 1)) for c in (cells[t] for t in range(types))]
    return "".join(kept), {"PLAN_CACHE_BYTES": arena, "PLAN_COLLECTION_COUNT": len(collections)}, \
        {"PLAN_COLLECTIONS": collections or [0]}


def ram_buffers(table_bytes):
    """A section's RAM buffers: the result's and the experts' small, the table's `table_bytes`."""
    return ("nn__ram_buffer_result__size_bytes:64\nnn__ram_buffer_result__qty:1\n"
            "nn__ram_buffer_experts__size_bytes:64\nnn__ram_buffer_experts__qty:1\n"
            "nn__ram_buffer_table__size_bytes:%d\nnn__ram_buffer_table__qty:1\n" % table_bytes)


class Seats:
    """A card's conversations, a seat each (NN-155): each seat's names, the view its steps run in, and the seat a
    thread's steps are on."""

    @property
    def SEAT(self):
        """The seat `on_seat` chose on this thread, 0 where it chose none: each seat's thread steps its own."""
        return getattr(self.__dict__.setdefault("_seat_thread", threading.local()), "seat", 0)

    @SEAT.setter
    def SEAT(self, seat):
        self.__dict__.setdefault("_seat_thread", threading.local()).seat = seat

    @staticmethod
    def seat_name(name, seat):
        """Seat `seat`'s own name for a buffer, a table or an array: seat 0's is the name itself."""
        return name if seat == 0 else "%s_s%d" % (name, seat)

    @staticmethod
    def view_of(seat):
        """The view seat `seat`'s steps run in (▶ `load`)."""
        return "names_s%d" % seat

    def _seat_names(self, seat, enter):
        """Seat `seat`'s own names bound over the program's — or left again — for its views (▶ `load`)."""
        m = self.m
        if enter:
            text = " ".join("(sys__closure_bindings__add %d '%s %s)" % (m.env, n, self.seat_name(n, seat)) for n in self.SEAT_NAMES)
        else:
            text = " ".join("(sys__closure_bindings__remove %d '%s)" % (m.env, n) for n in self.SEAT_NAMES)
        m.must("(begin %s (< 0 1))" % text, "seat %d's names" % seat, "sys__value_true")

    def place(self, seat):
        """Seat `seat`'s card — its worker — and its seat on that card."""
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


class Planes:
    """Integer arrays the program reads, and the slice's parts as the rows' words read them."""

    def _int_array(self, name, values):
        """A node array of integers, bound by name — filled a hundred at a time, as a program must fit one heap chunk."""
        m = self.m
        m.node_array(name, len(values))
        for at in range(0, len(values), 100):
            m.must("(begin %s (< 0 1))" % " ".join("(sys__node_array__set %s %d %d)" % (name, i, v)
                                                     for i, v in enumerate(values[at:at + 100], at)),
                   "the array %s" % name, "sys__value_true")

    def _slice_plane(self, name):
        """A part of the slice (▶ `_plan`'s SLICE) as a plane of its slot: a view the rows' words read and write."""
        at, size = self.SLICE[name]
        return "(nn__element_cache__view 0 %d 0 %d %d)" % (self.T_SLICE, at, size)

    def _slice_vector(self, name):
        """A part of the slice the program reads whole, as a vector of its halves over the slot: `part_rows` and
        `embed_slice` take views of it, and nn's typed verbs refuse a buffer nobody typed (NPDT). Every part the program
        names — the residual rows, the mixed rows, the handed inputs, the routed rows — holds halves."""
        return "(nn__vector__view %s 0 %d nn__vector__datatype__fp16)" % (self._slice_plane(name), self.SLICE[name][1] // 2)


class SocketNames:
    """The names a buffer or a table takes on another CPU socket, or on another card of a group."""

    @staticmethod
    def _socket_name(name, s):
        """A CPU worker's buffer's or table's name on socket `s` (`experts_sockets`): the first socket's are the one CPU
        worker's names."""
        return name if s == 0 else "%s_%d" % (name, s)

    def _named(self, name, card):
        """A buffer's or a table's name on card `card` of a tensor-parallel group: card 0's are the one-card names."""
        return name if card == 0 else "%s_%d" % (name, card)


class Lending:
    """A card's cache rows its conversations have not reached, lent to its tier of experts (nn's `__lendable`)."""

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
