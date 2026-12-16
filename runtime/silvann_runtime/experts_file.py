"""A MODEL'S ROUTED EXPERTS READ FROM THE DISK INTO A CACHE OF A CPU WORKER'S SLOTS — the RAM holds the ones in use, the
disk the rest.

A CPU worker's experts live in one collection of equal slots. With memory for all of them they are copied in at the load;
without it, the slots are a cache: an expert a token picks and the cache does not hold is read into a slot from where it
lies in the pack — or, where the pack does not lay a worker's share as its slots do, from a file written once in their
own layout, from the bundle, which stays as it was published — the least recently used given up for it (nn's loader).
```
  <dir>/partNofP.bin        every expert of every layer the model routes, part N of P, at its slot's offset
  <dir>/partNofP.bin.json   what it was written for — the bundle, the split, the slot's shape, the offsets — written
                            last, so a file cut short is written again
```
A run over a subset of the layers (a test's) gets files of its own, named by the layers, so it never overwrites the
model's. ⭐ A SOCKET'S FILE ON ITS OWN MOUNT (NN-148 ③): `directory` a list, one a part — each socket's share on that
socket's own memory (a DL380's PMem in App Direct, a mount a socket), read as the disk is; `plan` a list too where the
parts are not one shape (DeepSeek's 1,024 and 1,280 of 2,304). `experts_split` writes them ahead of a boot. ⭐ THE FOLDER
SPLIT IN PLACE: over two sockets the folder's own `experts/part1of2.bin` and `part2of2.bin` are the model's experts, freed
from its layers' files (▶ `experts_split.settle`) — `shares` hands the loaders below where each layer lies in them.
"""
import hashlib
import re
import json
import os

import numpy as np

from .machine import EngineError
from .model_folder import Refused, retired_value
from .system import BINARY, WINDOWS, lock, lockable, memory, resident, spans, write_at


def available():
    """The memory the system says it can give without swapping, in bytes."""
    return memory()[1]


def capped():
    """This process's cgroup's memory limit when it has one (a `systemd-run -p MemoryMax=…` scope, a container) — what
    holds the process's own memory as well as its cache — else None."""
    try:
        with open("/proc/self/cgroup") as f:
            path = next(l.strip().split(":", 2)[2] for l in f if l.startswith("0::"))
        with open(os.path.join("/sys/fs/cgroup", path.lstrip("/"), "memory.max")) as f:
            said = f.read().strip()
        if said != "max":
            return int(said)
    except (OSError, StopIteration, ValueError):
        pass
    return None


def limit():
    """What this process may hold: its cgroup's memory limit when it has one, else what the system says is available."""
    cap = capped()
    return available() if cap is None else min(cap, available())


def free():
    """What this process may still take: its cgroup's limit less what the cgroup holds and cannot give back — its
    anonymous memory, with no swap to give it to — else what the system says is available."""
    try:
        with open("/proc/self/cgroup") as f:
            path = next(l.strip().split(":", 2)[2] for l in f if l.startswith("0::"))
        base = os.path.join("/sys/fs/cgroup", path.lstrip("/"))
        with open(os.path.join(base, "memory.max")) as f:
            said = f.read().strip()
        if said != "max":
            with open(os.path.join(base, "memory.stat")) as f:
                anon = next(int(l.split()[1]) for l in f if l.startswith("anon "))
            return min(int(said) - anon, available())
    except (OSError, StopIteration, ValueError):
        pass
    return available()


def own():
    """What this process holds of its own now — its anonymous memory (Linux), its private bytes (Windows) — which a cache
    of experts must leave room beside; 0 where neither can be read."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                   "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                                   "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = wintypes.HANDLE
            k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            c = Counters()
            c.cb = ctypes.sizeof(Counters)
            if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return int(c.PrivateUsage)
        except Exception:                                   # noqa: BLE001 — a count it cannot read is 0, never a failed boot
            pass
    return 0


def cache_bytes(total, ram_gb=None, beside=0):
    """How much of `total` bytes of experts a cache in memory holds: `ram_gb` when a config says so, else what the process
    may hold less what everything else takes — a quarter of it, at least 3 GB and at most 4, or (under a cgroup, whose
    limit counts it) what the process holds of its own already and 3 GB more, whichever is larger — and less `beside`, what the process holds in RAM beside its
    experts by the config's word (an n-gram table, ▶ `ram_table`). `MEASURED` on node03, the 35B under an 8 GB cap: with
    2 GB kept the cgroup killed the process (5.7 GB of its own memory and 1.5 GB of mapped files at the kill) — the card's
    pinned host memory cannot be given back, and the cap counts it. `REASONED` for the process's own: the search's trials
    held 3.1 to 4.6 GB of it before a boot (node03, the 35B from the disk, measurements/2026-11-26_v180_candidate.md),
    more than a 10 or 16 GB PC's quarter keeps."""
    global SIZED
    if ram_gb is not None:
        got = min(total, int(float(ram_gb) * (1 << 30)))
        SIZED = dict(cache=got, named=True)
        return got
    held = limit() - int(beside)
    reserve = max(min(4 << 30, max(3 << 30, held // 4)), own() + (3 << 30))
    if capped() is None:
        # ⛳ WITH NO CGROUP, WHAT THE SYSTEM SAYS IS AVAILABLE ALREADY LEAVES OUT THIS PROCESS'S OWN MEMORY — so it is not
        #   kept again: on Windows a 16 GB PC with a GTX 1660 left Inkling 2 Mini's cache 0 experts after the search's
        #   first trial (its private bytes, CUDA's committed memory among them, counted twice; a tester, 2026-12-02)
        reserve = max(3 << 30, min(4 << 30, held // 4))
    got = max(0, min(total, held - reserve))
    SIZED = dict(cache=got, named=False, held=held, reserve=reserve, cgroup=capped() is not None)
    return got


SIZED = None             # the last cache `cache_bytes` sized, for the boot's line (▶ `cache_said`)


def cache_said(slots=None):
    """The line a boot says of its experts' cache in RAM — its size and why, so a report shows it — from the last one
    `cache_bytes` sized; None where none was."""
    s = SIZED
    if s is None:
        return None
    size = "a cache of %.1f GB in RAM%s" % (s["cache"] / 2**30, " (%d experts)" % slots if slots else "")
    if s["named"]:
        return "the experts from the disk: %s, as the config's experts_ram_gb says" % size
    return ("the experts from the disk: %s — %.1f GB this process may hold %s, %.1f GB of it kept beside the cache "
            "(experts_ram_gb in the config sets the cache's size instead)"
            % (size, s["held"] / 2**30, "under its cgroup's limit" if s["cgroup"] else "as the system has available",
               s["reserve"] / 2**30))


# what the experts in RAM leave beside them: the process's own memory and the system's spare
OWN = 2 << 30            # MEASURED on node03 (measurements/2026-10-14_v080rc1_on_node03.md): beside its experts the
                         # server holds 1.2-1.7 GiB booted (the 122B; the bench's process 1.0 the 35B, 1.3 the 122B, 1.5
                         # GLM), 2.0 with a Word file, a GIF and an MP4 answered — and, while a video is read, what that
                         # holds (`vision.video_ram`: the config's `max_tokens_per_video` of the model's tokens)
SPARE = 500 << 20        # what is left to the system — ⚖ 2026-10-14, "a flat 500mb of spare ram"
FILES_SHARE = 0.10       # what DeepSeek's experts in RAM, and an n-gram table copied there (▶ `ram_table.place`), leave of
                         # what this process may hold, beside the spare: the system's own and the files it reads in place
                         # (DeepSeek's n-gram tables, its layers mapped from their files). MEASURED node03 2026-10-21: with
                         # none left, 38 of DeepSeek's 40 layers in RAM filled the swap
                         # (measurements/2026-10-21_deepseek_chat_node03.md)


def in_ram(need, held=None, video=0, own_bytes=None):
    """Whether `need` bytes of experts go in RAM: they, the server's own memory beside them (`OWN`, and `video`, what
    reading a video holds — `vision.video_ram`) and the system's spare fit in what this process may hold (`held`, by
    default `limit`: a container's or a capped scope's cgroup limit, else what the system has available).

    The process's own memory is counted once. What the system has available is net of what this process holds already
    — the engine, the card's host memory, the trial boots' — so of `OWN` only what it does not hold yet is taken from
    it; a cgroup's limit counts everything the process holds, so there the larger of `OWN` and what it holds now is.
    `MEASURED` 2026-11-06 on the precision, 62 GB (measurements/2026-11-06_home_rows_precision.md ③): the 122B's
    54.141 GiB of experts + OWN 2 + the spare 0.488 against 56.521 GiB available, the process already holding 4.254 —
    `OWN` taken twice, RAM missed by 0.108 GiB, and its experts read from the disk at 10.11 tokens/s where in RAM with a
    tier they answer 16.43. `own_bytes`: a family's own measure of what its process holds beside its experts (its
    `HOST_OWN`, ▶ `own_beside`)."""
    held = limit() if held is None else held
    return need + own_beside(held, own_bytes) + video + SPARE <= held


def own_beside(held, own_bytes=None):
    """What of `held` the server's own memory takes beside its experts, counted once: `OWN`, or `own_bytes` — a family's
    own measure (its `HOST_OWN`), below `OWN` or above it. With no cgroup `held` is what the system has available, net of
    what this process holds already (`resident`), so only the rest of its own is taken from it; a cgroup's limit counts
    everything the process holds, so there the larger of its own and what it holds now is."""
    total = OWN if own_bytes is None else int(own_bytes)
    mine = resident()
    return max(0, total - mine) if held >= available() else max(total, mine)


# ⛔ what a seated boot whose experts come from the disk is told — every family's seats (⚖ 2026-11-06 *"experts need to
#   be in ram, otherwise we dont know which one to evict since multiple convs have a different list. so we have to refuse
#   it, unless we rework the l2 setup to work independently with its own thread"*): from the disk RAM is a cache of the
#   experts, and which it keeps is each conversation's own choice
SEATED_FROM_DISK = ("several conversations at once take every expert in RAM — experts_from 'ram', not 'disk': from the "
                    "disk RAM is a cache of the experts, and which it keeps is each conversation's own choice, which "
                    "nothing yet keeps for several")


def choose(experts_from, need, video=0):
    """`"ram"` or `"disk"` for `experts_from` as a config says it: `"auto"` is RAM where the experts fit in it (`in_ram`),
    else the disk — a cache of experts in memory, read from the file as they are wanted."""
    retired = retired_value("experts_from", experts_from)
    if retired:
        raise Refused(retired)
    if experts_from not in ("auto", "ram", "disk"):
        raise Refused("experts_from is 'auto', 'ram' or 'disk', not %r" % (experts_from,))
    if experts_from == "auto":
        return "ram" if in_ram(need, video=video) else "disk"
    return experts_from


# ⭐ THE CARD FAMILIES THAT MULTIPLY EXPERTS IN INTEGERS: amd_rocm_base's (the MI50's ROCm 6 and ROCm 7's) answer nn's
#   integer expert doors — the grouped int8 GEMVs a position's experts run and the int8 expert-major GEMM a prompt's rows
#   run (▶ its overrides' turboquant.cuh and expert.cuh, NN-265) — so a card's experts table there takes `experts_int8`
#   as the CPU's does, and a position's experts and a prompt's rows are one arithmetic on either side. Every other card
#   would run them on nn's generic bodies (an MI50's prompt 35× slower, measurements/2026-12-08_inkling_int8_card_node03.md):
#   its tables stay exact.
INT8_CARD_FAMILIES = ("amd_rocm6_wave64", "amd_rocm10")

# ⭐ THE ROUTED EXPERTS' ARITHMETIC, ONE FOR THE MACHINE (NN-272, ▶ src/docs/design/pending/integer_experts.md §3): A — x
#   in int8 with one scale a vector, a row's products one int32, nn's `int8_vector` doors — or exact, chosen for every
#   worker at once from where the experts run and what each family declares: whether the CPU's family prefers A
#   (`prefers_a`: x86_base and x86_avx2, with AVX-512 or without — ⚖ 2026-12-14, NN-292) and whether a family
#   answers A's doors (`A_FAMILIES`). The card families that answer them prefer exact on their own: the MI50's A GEMVs are
#   1.6 – 2.4× its exact ones (measurements/2026-12-09_nn272_int16_prototype_node03.md), the 5060 Ti's prompt GEMM in A
#   3.5 – 8× its exact one on the tensor cores (measurements/2026-12-09_nn272_cuda_a_precision.md).
A_FAMILIES = ("x86_base", "x86_avx2", "amd_rocm6_wave64", "amd_rocm10", "nvidia_cuda12", "nvidia_opencl1")


def prefers_a(machine):
    """Whether the CPU's family prefers A: x86_base and x86_avx2, on every x86 processor."""
    return getattr(machine, "cpu", None) in ("x86_base", "x86_avx2")


# ⭐ THE RULE WHERE NO CONFIG NAMES `experts_int8` (⚖ 2026-12-10 *"yes for A when mixed setup, precise stays precise for
#   now, ok, ok"*), by where the experts run:
#   · MIXED — the CPU computes some of a token's experts and a card the rest (a card's tier beside the CPU): A on both
#     sides where the card's family and the CPU's answer A's doors — one arithmetic for a position's experts and a prompt's
#     rows on either side, and each pick's product kept apart and summed once in ascending expert index, the answer the
#     CPU alone gives (▶ integer_experts.md §2). Beside a card without A's doors the CPU keeps its integers on x86_base (⚖
#     12-08, ▶ `int8`), and both sides are exact elsewhere. `MEASURED` node03: Qwen 4 beside a 1 GB tier a token ~6 %
#     faster in A than exact; A's perplexity within 0.23 % of exact's, Inkling 2 Mini's and Qwen 4's, on the CPU alone and
#     beside a 2 GB tier (measurements/2026-12-10_nn272_a_quality_node03.md).
#   · THE CPU ALONE — A where its family prefers it, in the per-32 int8's place: every x86 processor; exact on Arm. ⚖
#     2026-12-14 (NN-292) *"if they are the same then yea we promote it, it is just a config change and the users can set
#     experts_int8 = false manually"*, then A on every x86 CPU. `MEASURED` the DL380's Gold 6252 (AVX-512 with VNNI), four
#     interleaved rounds an arm: the prompt within 1 % of exact's, the decode 2.6 % (GLM 5.3 Flash) and 9.0 % (Qwen 3.6
#     35B-A3B) faster alone, 12.8 % beside one MI50 with no tier; HF's checks pass in each
#     (measurements/2026-12-13_v300_rows_dl380.md ④). `REASONED` from the Precision's W-2123 (AVX-512 without VNNI) beside
#     a tier, A 5 – 12 % slower there (measurements/2026-12-13_v300_rows_precision.md): such a processor pays for the one
#     rule, and `experts_int8` false gives its exact back.
#   · A CARD ALONE — every expert on the card, or a group's cards — exact: "precise stays precise".
#   A named `experts_int8` decides for every worker: true A, false exact.
def arithmetic(experts_int8, machine, cpu=True, card=False):
    """The routed experts' arithmetic for the whole machine, `"a"` or `"exact"`: `experts_int8` as a config names it — true
    A, false exact — or, left out (`None`), the rule above for where the experts run: `cpu` whether the CPU computes any of
    them, `card` whether a card does. A named A beside a card without A's doors is the CPU's alone."""
    if experts_int8 is not None:
        return "a" if experts_int8 else "exact"
    cpu_family, card_family = getattr(machine, "cpu", None), getattr(machine, "silicon", None)
    if cpu and card:
        if card_family in A_FAMILIES and cpu_family in A_FAMILIES:
            return "a"
        return "a" if cpu_family == "x86_base" else "exact"
    if cpu:
        return "a" if prefers_a(machine) else "exact"
    return "exact"


def int8(experts_int8, machine, applies=True, tier=False):
    """`experts_int8` as a config says it, or where it leaves it out (`None`) the CPU's own: the products in integers where
    the experts are the CPU's (`applies`) and its family is x86's — x86_base, and x86_avx2 with AVX-512 or without (⚖
    2026-12-14, NN-292: ▶ the rule above `arithmetic`) — and exact on Arm. ⛳ AND EXACT
    BESIDE A CARD'S TIER (`tier`), unless a config names it (NN-265): the card computes its tier's experts, and a prompt's
    streamed onto it, exactly where its family answers no integer doors (▶ INT8_CARD_FAMILIES: there a named int8 is the
    card's tables' too) — so a position's experts on the CPU in integers
    and the same expert in a prompt's rows on the card would be two arithmetics, and the prompt read as rows parts from it
    read a position at a time (Qwen 4's check 0.266 against the model's own 0.263; Inkling 2's steps after the prompt
    1.513 against 1.166 — measurements/2026-12-08_inkling_int8_card_node03.md). x86_base keeps its integers beside a tier
    too (⚖ 12-08 *"it might be necessary for older setups like the ddr3 ones with ivy bridge"*): its floats are AVX without
    FMA where F16C is, nn's generic bodies where it is not (Sandy Bridge), its integers SSSE3's — the faster, and the
    two forms part there until a card multiplies its tier's experts in integers too. ⚖ 2026-12-03
    *"it feels like i should make the int8 auto select as true with avx and avx2 but maybe as false with avx512/vnni"*,
    2026-12-04 *"go with the int8 split"*. `MEASURED` a token's eight experts drawn from 8,000 MB on one Gold 6252 socket
    (measurements/2026-12-03_nn223_gemm_peak_dl380.md ③): AVX2's integers 1.7× its exact, AVX-512's (VNNI) 1.17 – 1.29×;
    node03's Broadwell ~2× (measurements/2026-12-03_nn252_x86_base_experts_node03.md ⑥); x86_base's integer bodies are
    SSSE3's, nn's own bytes (NN-252)."""
    if experts_int8 is None:
        cpu = getattr(machine, "cpu", None)
        return bool(applies) and (cpu == "x86_base" or cpu == "x86_avx2" and not tier)
    return bool(experts_int8)


def cpu_device(machine, need=0):
    """The CPU worker's device: 0, the whole machine — its pool on every socket's cores, its large memory interleaved over
    the nodes (▶ x86_avx2's `memory_allocate`). `need`: the bytes of experts the worker holds in RAM."""
    return 0


def _socket_available(s):
    """What socket `s`'s node has free for the experts, in bytes — its free memory and its reclaimable page cache
    (`/sys/devices/system/node/node<n>/meminfo`, the nodes in order); None where the system does not say."""
    try:
        nodes = sorted(int(d[4:]) for d in os.listdir("/sys/devices/system/node") if d.startswith("node") and d[4:].isdigit())
        with open("/sys/devices/system/node/node%d/meminfo" % nodes[s]) as f:
            kb = {k.strip(): int(v.split()[0]) for k, v in (re.split(r"Node \d+ ", line, maxsplit=1)[1].split(":", 1) for line in f)}
        return (kb["MemFree"] + kb.get("Inactive(file)", 0)) * 1024
    except (OSError, IndexError, KeyError, ValueError):
        return None


def _socket_fits(s, need, what="SILVANN_CPU_SOCKET %d"):
    """Refused where socket `s`'s node has not room for `need` bytes of experts beside the system's spare: a page a bound
    node cannot give is a failed allocation, not a far one."""
    room = _socket_available(s)
    if room is not None and need + SPARE > room:
        raise Refused("%s: its node has %.1f GiB free, the experts in RAM %.1f GiB" % (what % s, room / 2 ** 30, need / 2 ** 30))


def sockets(experts_sockets, machine, need, applies=True, why=""):
    """`experts_sockets` as a config says it — how many CPU workers hold the routed experts: 1, the whole machine's (▶
    `cpu_device`); 2, a worker a socket (the x86 family's devices 1 and 2), each holding its share of every layer's experts
    (▶ `shares`) in its own node's memory and its pool on its own cores, so each socket's threads read only the pages on
    their socket. `need`: the bytes of experts in RAM, half on each node. Refused where it does not apply (`applies`
    false, `why` the reason), where the processors' family has not two sockets here, or a node has not room for its half.
    NN-250: the whole machine's pool reads each expert half from the other node — its pages interleaved, its threads on
    both sockets — and two sockets read their experts no faster than one, `MEASURED` node03 44 – 50 GB/s in integers
    against 45 – 50 (measurements/2026-12-03_nn252_x86_base_experts_node03.md ⑥). `MEASURED` node03 a socket each, every
    expert on the CPU (measurements/2026-12-09_nn250_sockets_node03.md ④): Inkling's decode 1.043×; the 35B's 0.773× and
    Qwen 4's 0.780×, whose pictures renumber the picks (ai_qwen_3's verb takes no range, ▶ qwen3_5_cpu.lisp `socket_xq`)."""
    if isinstance(experts_sockets, bool) or experts_sockets not in (1, 2):
        raise Refused("experts_sockets is 1 or 2, not %r" % (experts_sockets,))
    if experts_sockets == 1:
        return 1
    if not applies:
        raise Refused("experts_sockets 2: %s" % why)
    devices = machine.e.devices(machine.cpu) if machine is not None else 0
    if devices < 3:
        raise Refused("experts_sockets 2 needs two NUMA nodes, a CPU worker each — the processors' family %s has %d "
                      "socket(s) here" % (getattr(machine, "cpu", "?"), max(0, devices - 1)))
    for s in range(experts_sockets):
        _socket_fits(s, need // experts_sockets, "experts_sockets 2, socket %d")
    return experts_sockets


def shares(experts, workers):
    """Each CPU worker's share of a layer's experts, (first, count) — the experts first … first + count − 1, a contiguous
    run, as a tensor-parallel group's card holds its range (nn's `nn__routed` `first` and `count`)."""
    return [(w * experts // workers, (w + 1) * experts // workers - w * experts // workers) for w in range(workers)]


def of_part(value, part):
    """A part's own of a `directory` or a `plan` given one a part (a list), else the one value every part shares."""
    return value[part] if isinstance(value, (list, tuple)) else value


def layout(layers, experts, slot_bytes):
    """Where each expert is in a file: layer by layer, expert by expert, a slot each — [(layer, expert, offset)]."""
    return [(l, x, (i * experts + x) * slot_bytes) for i, l in enumerate(layers) for x in range(experts)]


def ensure(bundle, workers, plan, layers, experts, directory, pieces, all_layers, progress=None):
    """Each worker's file, written if it is missing or was written for something else: {part: path}."""
    tag = "" if list(layers) == list(all_layers) else ".layers-" + hashlib.sha256(
        json.dumps(list(layers)).encode()).hexdigest()[:10]
    todo, paths = [], {}
    for _, part, parts in workers:
        p = of_part(plan, part)
        size = p.slot_bytes * experts * len(layers)
        places = [[l, x, off] for l, x, off in layout(layers, experts, p.slot_bytes)]
        ident = hashlib.sha256(json.dumps(dict(pack=bundle.manifest, parts=parts, part=part, size=size,
                                               slot=[p.up_data, p.up_lut, p.down_data, p.down_lut],
                                               layout=places), sort_keys=True, default=str).encode()).hexdigest()
        path = paths[part] = os.path.join(of_part(directory, part), "part%dof%d%s.bin" % (part + 1, parts, tag))
        try:
            fresh = json.load(open(path + ".json"))["ident"] == ident and os.path.getsize(path) == size
        except (OSError, ValueError, KeyError):
            fresh = False
        if not fresh:
            todo.append((path, ident, size, part, parts, {(l, x): off for l, x, off in places}))
    if todo:
        from . import experts_split
        rec = experts_split.state_of(bundle.path) or {"moved": {}}
        split = sorted({v["layer"] for v in rec["moved"].values()} & set(layers))
        if split:                           # the folder split in place: its freed bytes are no expert's to copy
            raise Refused("%s is split in place over two sockets (layer %d …), so the experts' files in %s cannot be "
                          "written from it: boot it once over two sockets with no experts_dir (it reads its own shares), "
                          "or put it back first (silvann stitch %s)" % (bundle.path, split[0], of_part(directory, todo[0][3]),
                                                                       os.path.basename(bundle.path.rstrip(os.sep))))
        _write(bundle, todo, plan, layers, experts, directory, pieces, progress)
    return paths


def cache_experts(m, bundle, workers, plan, layers, experts, directory, pieces, all_layers, expert_type=0,
                  progress=None, shares=None):
    """Every layer's experts on each CPU worker as a CACHE in its own memory, read as they are wanted (nn's loader,
    straight from the drive) — from the pack itself where its experts lie as the slots take them (`_in_place`, NN-97:
    nothing written beside it), else from the worker's file, written first if it is not there. Answers each worker's
    backing tables, {(worker, layer): name}, for the experts tables to name. ▶ nn's `nn__expert__backing`. `shares`:
    the folder split in place (▶ `experts_split.Shares`), each worker's share read where each layer lies."""
    if shares is not None:
        lie, paths = None, {part: shares.paths[part] for _, part, _ in workers}
    else:
        lie = _in_place(bundle, workers, layers, experts, pieces, [of_part(plan, part).slot_bytes for _, part, _ in workers])
        paths = None if lie is not None else ensure(bundle, workers, plan, layers, experts, directory, pieces, all_layers,
                                                    progress)
    names, whole = {}, plan
    for w, part, parts in workers:
        plan = of_part(whole, part)
        m.act_as(w)
        loader = m.loader()
        for l in layers:
            loader.layer_width(l, expert_type, experts)
        handles = {}
        for i, l in enumerate(layers):
            if lie is not None:
                path, slices = lie[part][l]
                if path not in handles:
                    handles[path] = _open(m, path, "the pack's")
                row = [handles[path]] + [v for s in slices for v in s]
            else:
                if part not in handles:
                    handles[part] = _open(m, paths[part], "the experts' file")
                at = shares.at(part, l) if shares is not None else i * experts * plan.slot_bytes
                row = [handles[part], at, plan.slot_bytes, 0, plan.slot_bytes]
            names[(w, l)] = "bk%d_%d" % (l, w)
            m.table(names[(w, l)], row + [0] * (CELLS - len(row)))
    return names


SLICES = 8      # an expert's byte runs a backing names (nn's `NN__EXPERT__SLICES`)
PAGE = 4096     # what a read straight from the drive takes whole: its offset, its length and its memory
GAP = 64 << 10  # the most of a slot's padding one run reads over (▶ `_runs`)
CELLS = 1 + 4 * SLICES      # a backing as a program holds it: the file, then each slice's start, bytes, place, stride
_UNSPELLED = set(" \t\r\n()'\"")    # what ends a name in a program: a path holding one cannot be handed as a name


def _in_place(bundle, workers, layers, experts, pieces, slot_bytes):
    """`slot_bytes` a worker's slot, or one a worker in `workers`' order. Where a worker's experts lie in the pack itself — {part: {layer: (its file, [(expert 0's slice there, its bytes,
    its place in the slot, the step to the next expert's), ...])}} — when every piece `pieces` cuts, of every expert, is
    a run of its layer's mapped file and each slice steps by one stride; else None, and the file is written (NN-97).
    A Qwen layer's four slices, its experts stacked by tensor, and GLM's six on one socket lie so; a socket's share of
    GLM's down rows (a column cut of each) and a LoRA's experts (another file) do not. The slices are read as few runs
    as they lie in (`_runs`): a pack with one record an expert, in the slot's order, is one run an expert."""
    found = {}
    for i, (_, part, _parts) in enumerate(workers):
        found[part], size = {}, slot_bytes[i] if isinstance(slot_bytes, (list, tuple)) else slot_bytes
        for l in layers:
            view = np.frombuffer(bundle.blob(l), dtype=np.uint8)
            base, end = view.ctypes.data, view.ctypes.data + view.nbytes

            def runs(x):
                out = []
                for into, piece in pieces(view, l, x, part):
                    a = piece.ctypes.data
                    if not (piece.flags.c_contiguous and base <= a and a + piece.nbytes <= end):
                        return None
                    out.append((a - base, piece.nbytes, into))
                return out
            first = runs(0)
            if first is None or not first or len(first) > SLICES:
                return None
            later = runs(1) if experts > 1 else first
            if later is None or len(later) != len(first):
                return None
            step = [b[0] - a[0] for a, b in zip(first, later)]
            for x in range(2, experts):
                got = runs(x)
                if got is None or len(got) != len(first) or any(
                        g != (f[0] + x * s, f[1], f[2]) for g, f, s in zip(got, first, step)):
                    return None
            path = os.path.join(bundle.layer_dir(l), bundle.manifest["layout"]["weights_bin"])
            found[part][l] = (path, _runs([(f[0], f[1], f[2], s) for f, s in zip(first, step)], size,
                                          os.path.getsize(path), experts))
    return found


def _runs(slices, slot_bytes, file_bytes, experts):
    """An expert's slices as few reads as the pack allows: two that step alike and lie apart in the file as in the slot,
    the gap between them the slot's padding (at most `GAP`), are one run; and a run that starts on a page and ends
    inside one is taken on to that page's end where the slot has room before the next run and the file has the bytes —
    so the drive is asked once an expert, straight into the slot. ⛳ FOUR READS TO FOUR PLACES TOOK ~1.3x ONE READ OF THE
    SAME BYTES: the 122B's experts from node03's NVMe array, 8.0-8.3 tokens a second from the pack stacked by tensor, 9.2
    from the file in the slots' order, 9.3-9.4 from the pack one record an expert — `MEASURED` 2026-10-23,
    measurements/2026-10-23_nn97_one_run_node03.md."""
    out = []
    for f, n, into, step in sorted(slices, key=lambda v: v[2]):
        if out:
            pf, pn, pinto, pstep = out[-1]
            gap = into - (pinto + pn)
            if step == pstep and 0 <= gap <= GAP and f - pf == into - pinto:
                out[-1] = (pf, into + n - pinto, pinto, pstep)
                continue
        out.append((f, n, into, step))
    for i, (f, n, into, step) in enumerate(out):
        whole = (n + PAGE - 1) // PAGE * PAGE
        room = out[i + 1][2] if i + 1 < len(out) else slot_bytes
        if (whole != n and f % PAGE == 0 and into % PAGE == 0 and step % PAGE == 0 and into + whole <= room
                and f + (experts - 1) * step + whole <= file_bytes):
            out[i] = (f, whole, into, step)
    return out


def _open(m, path, what):
    """`path` opened by the worker's family (`sys__file__open`), its handle."""
    if _UNSPELLED & set(path):
        raise Refused("%s %r holds a space or a bracket, which a program cannot name: move the models to a folder "
                      "without one (`silvann data <folder>`)" % (what, path))
    kind, handle = m.run("(sys__file__open '%s)" % path)
    if kind != m.K["sys__value_int"] or handle == 0:
        raise Refused("%s %s could not be opened" % (what, path))
    return handle


def _write(bundle, todo, plan, layers, experts, directory, pieces, progress):
    """Each file: every expert's part in its slot's layout, at its slot's offset — a layer's blob read once for all."""
    fds = []
    for path, ident, size, part, parts, off in todo:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path + ".json"):
            os.remove(path + ".json")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | BINARY, 0o644)
        os.ftruncate(fd, size)
        fds.append(fd)
    slots = {part: np.zeros(of_part(plan, part).slot_bytes, np.uint8) for _, _, _, part, _, _ in todo}
    for i, l in enumerate(layers):
        view = np.frombuffer(bundle.blob(l), dtype=np.uint8)
        for fd, (_, _, _, part, _, off) in zip(fds, todo):
            slot = slots[part]
            for x in range(experts):
                for into, piece in pieces(view, l, x, part):
                    slot[into:into + piece.nbytes] = piece
                write_at(fd, slot, off[(l, x)])
        if progress:
            progress(i + 1, len(layers), "experts")
    for fd, (path, ident, size, part, parts, _) in zip(fds, todo):
        os.fsync(fd)
        os.close(fd)
        with open(path + ".json", "w") as f:
            json.dump(dict(ident=ident, bytes=size, part=part, parts=parts), f)


# ⭐ THE EXPERTS LOCKED INTO RAM (`experts_lock`, node-01's NN-99 ④ item): opt-in, for a machine whose `vm.swappiness`
#   still lets the kernel swap experts out to keep files cached — Linux's mlock, which needs `ulimit -l` past the experts.
def lock_check(on, where, total):
    """`experts_lock` refused at once where it cannot hold: the experts not copied into RAM (`where` not "ram"), or more of
    them (`total` bytes) than this process may lock (`ulimit -l`) — before a long load."""
    if not on:
        return
    if where != "ram":
        said = {"card": "on the card", "disk": "read from the disk"}.get(where, repr(where))
        raise Refused("experts_lock locks the experts the CPU holds in RAM (experts_from 'ram'), and here they are %s" % said)
    most = lockable()
    if most == 0:
        raise Refused("experts_lock is Linux's (mlock): on this system the experts stay in RAM as the system keeps them")
    if most is not None and total > most:
        raise Refused("experts_lock: %.1f GB of experts, and this process may lock %.1f GB (ulimit -l) — raise memlock for "
                      "this user (/etc/security/limits.conf, then log in again) or leave experts_lock off"
                      % (total / 2 ** 30, most / 2 ** 30))


def lock_experts(on, addresses, size):
    """`experts_lock`'s lock once the experts are loaded: each at `addresses`, `size` bytes. The GB locked, 0 when off."""
    if not on:
        return 0.0
    try:
        return lock(spans(addresses, size)) / 2 ** 30
    except OSError as ex:
        raise Refused("experts_lock: the system would not lock the experts — %s" % ex.strerror)


# ⭐ THE CPUS' EXPERTS REGISTERED WITH THE CARDS (`experts_register`, NN-115): the experts in RAM page-locked and mapped for
#   each card a tier is fed to, so a promotion is copied by the card's copy engine straight from where the expert lies and
#   no loader thread copies it through a staging buffer first — `MEASURED` (measurements/2026-10-24_nn115_link_node03.md):
#   four threads staging copies cost the CPUs' experts 10% of a prompt and 15% of an answer, copies read in place 2% and
#   5%. ⚖ 2026-10-24 Linux's alone: *"no pinning on windows"*.
# "auto" registers for the families in REGISTERS only, and none is: no card measured has gained by it. On an MI50 it
#   bought no rate — the 35B's prompt 125.0 against 125.6 staged (2026-10-24_nn115_in_place_node03.md), the 122B's 116.7
#   against 118.6 — and with the card filled to its last 91 MB the first read-back after the boot waited 15 s
#   (measurements/2026-10-27_nn131_trials_node03.md); on an RTX 5060 Ti it cost the prompt: the 122B 55.7-60.8 positions/s
#   registered against 73.3-86.2, the 35B 181 against 194-203, the answers the same (`MEASURED` the precision,
#   measurements/2026-10-27_nn131_122b_register_precision.md). `true` registers.
REGISTERS = ()


def register_of(setting, where, tier, silicon=None):
    """`experts_register` resolved before the load: whether the cards copy promotions straight from the CPUs' RAM.
    "auto": on Linux with the experts copied into RAM (`where` "ram"), a card's tier (`tier`) and the cards of a family
    in REGISTERS (`silicon`); `true` refused where it cannot hold."""
    if setting is False:
        return False
    can = not WINDOWS and where == "ram" and bool(tier)
    if setting == "auto":
        return can and silicon in REGISTERS
    if setting is not True:
        raise Refused("experts_register is \"auto\", true or false, not %r" % (setting,))
    if WINDOWS:
        raise Refused("experts_register is Linux's: on Windows a card's tier copies its promotions through staging")
    if not tier:
        raise Refused("experts_register registers the experts with a card's tier, and this model has none")
    if where != "ram":
        raise Refused("experts_register registers the experts the CPU holds in RAM (experts_from 'ram'), not %r" % (where,))
    return True


def register_experts(m, on, cards, addresses, size, required=False):
    """`experts_register`'s registration once the experts are loaded — each at `addresses`, `size` bytes — on every card
    worker in `cards` (▶ nn's `nn__expert_tier__register`), the spans rounded out to whole pages, so no page is registered twice.
    The GB registered, 0 when off or where the system refused it (a promotion then staged); `required` refuses instead."""
    if not on:
        return 0.0
    out = []
    for a, n in spans(addresses, size):
        lo, hi = a & ~4095, (a + n + 4095) & ~4095
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    was = m.worker
    try:
        for k in cards:
            m.act_as(k)
            for lo, hi in out:
                m.must("(nn__expert_tier__register %d %d)" % (lo, hi - lo), "the CPUs' experts registered with card %d" % k)
    except EngineError as ex:
        if required:
            raise Refused("experts_register: the card would not register the experts — %s" % ex)
        return 0.0
    finally:
        m.act_as(was)
    return sum(hi - lo for lo, hi in out) / 2 ** 30
