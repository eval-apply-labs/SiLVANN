import re

ID = 'silicon_seam_conformance'
SPEC_FILE = 'packages/sys/cpu/silicon/silicon__header.cuh'
HOST_PRIMITIVES = ('atomic.cuh', 'worker.cuh', 'memory.cuh')
# ⚖ *"primitives with the package"*: the arithmetic nn's kernels call is declared by nn, beside its doors
NN_SPEC_FILE = 'packages/nn/contracts/abi/gpu.cuh'
# nn's own answers to its primitives, which the contract declares: one lane of one block, libm's arithmetic
NN_BASE_FILE = 'packages/nn/gpu/silicon.cuh'
_HOST_THREADS = re.compile(r'^\s*#define\s+SYS__SILICON_FAMILY__RUNS_ON_HOST_THREADS\b', re.M)
# sys's doors, as the contract lists them, and the objects they are named by: a call is `sys__<object>__<method>`, the
#   family first, and a family's answer `sys_<family>__<object>__<method>`. A door of another object is a call this rule
#   does not read, which `check` reports as a door with no call.
SYS_DOORS_FILE = 'packages/sys/contracts/abi/gpu.cuh'
_DOOR_OBJECTS = ('memory', 'host_ram', 'device', 'side_channel', 'file', 'mark', 'step')
_DOOR_ROW = re.compile(r'X\(PKG,\s*(\w+\s*\**),\s*(sys__\w+),\s*SYS__SILICON_FAMILY__OF_THIS\(\w+\),\s*\(([^)]*)\)\)')
_EVALUATOR = 'evaluator'          # sys's cpu/silicon/: the evaluator's own primitives
_CPU_FAMILIES = ('host',)         # a family whose functions are plain host functions
SPEC_PHRASE = 'Each is DEFINED by exactly one backend, selected by the build.'
WHY = ('A backend that drops a verb, or defines one with a drifted parameter type, stops answering the '
       'seam silently: the link error only fires for a verb something CALLS, and the C++ harness the '
       'comment measured does not catch parameter drift at all (it overloads instead), so the mismatched '
       'definition becomes a second function nobody calls while every caller keeps the stand-in.')
MEASURED = ('2026-09-26: 24 verbs declared in silicon__header.cuh — 10 device and 14 host — and 13 in '
            "nn's gpu.cuh; backends amd_rocm6_wave64, evaluator, host, khronos_opencl2, nvidia_cuda12 and x86_avx2 "
            '(sys\'s cpu/silicon/ and each family under silicon_families/); 161 definitions found, 144 '
            'signature pairs compared, every backend set equal to the declared set, every signature '
            'identical. The scope is part of the comparison and not decoration: a host verb defined '
            '`__device__`, or a device verb defined without it, is a different function that C++ accepts '
            'and the caller never reaches. Re-derive: `python3 scripts/src_claim_gate.py | grep conformance`.')

_LEX = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*', re.S)

# a declaration ends in ';', a definition in '{'; the parameter list may run over several lines.
# `__device__` is OPTIONAL and CAPTURED: the seam has two sides, and which side a verb is on is part of
# what a backend owes. Matching only the device form is how twelve host verbs sat in the seam unwatched.
_SIG = re.compile(r'\bstatic\s+(__device__\s+)?(?:inline|SYS__NOINLINE|__forceinline__)\s+'
                  r'([A-Za-z_][A-Za-z0-9_ \t*&]*?)\b((?:sys__silicon|sys__(?:%s)|nn_base__silicon)__\w+)\s*\(([^)]*)\)\s*([;{])'
                  % '|'.join(_DOOR_OBJECTS), re.S)

_KEYWORD = {'void', 'int', 'char', 'unsigned', 'signed', 'long', 'short',
            'float', 'double', 'bool', 'const', 'volatile'}


def _strip_comments(text):
    return _LEX.sub(lambda m: m.group(0) if m.group(0)[0] in '"\'' else ' ', text)


def _norm(t):
    t = re.sub(r'\s+', ' ', t.strip())
    t = re.sub(r'\s*\*\s*', '* ', t)
    t = re.sub(r'\s*&\s*', '& ', t)
    return t.strip()


def _norm_param(p):
    p = _norm(p)
    if not p:
        return ''
    toks = p.split()
    # drop the parameter NAME; a bare type keyword or a pointer spelling is not a name
    if len(toks) >= 2 and re.fullmatch(r'[A-Za-z_]\w*', toks[-1]) and toks[-1] not in _KEYWORD:
        toks = toks[:-1]
    return ' '.join(toks)


def _params(raw):
    parts = [_norm_param(p) for p in raw.split(',')]
    parts = [p for p in parts if p]
    if parts == ['void']:
        parts = []
    return tuple(parts)


def _sig_for(family):
    """The signature pattern, widened to a silicon family's own prefix — `sys_amd_rocm_base__…` — which is how
    a family names the doors it defines. Its helpers — private to a file, or shared by the family's own files
    (`zzpackage`, which the C-subset gate keeps inside the family's folder) — and its `includes` are not doors."""
    objects = '|'.join(_DOOR_OBJECTS)
    return re.compile(_SIG.pattern.replace(r'((?:sys__silicon|sys__(?:%s)|nn_base__silicon)__\w+)' % objects,
                                           r'((?:sys__silicon|sys__(?:%s)|nn_%s__silicon|sys_%s)__(?!zzprivate|zzpackage|includes\b)\w+)'
                                           % (objects, re.escape(family), re.escape(family))),
                      re.S)


def _harvest(text, terminator, family=None):
    """-> list of (name, (scope, return-type, param-type-tuple))"""
    out = []
    for dev, ret, name, raw, term in (_sig_for(family) if family else _SIG).findall(_strip_comments(text)):
        if term == terminator:
            out.append((name, ('device' if dev.strip() else 'host', _norm(ret), _params(raw))))
    return out


def _spell(sig):
    """The signature as a reader would write it, so a mismatch names both sides in one line."""
    scope, ret, params = sig
    return '%s %s(%s)' % (scope, ret, ', '.join(params))


def _requests(files):
    """-> (declared sys verbs, nn's requests), each {name: signature}. What every package asks of silicon."""
    declared = dict(_harvest(files.get(SPEC_FILE, ''), ';'))
    nn = {n: sig for n, sig in _harvest(files.get(NN_SPEC_FILE, ''), ';') if n.startswith('nn_base__silicon__')}
    return declared, nn


def _runs_on_host_threads(files, source):
    """Whether the families built from `source` compile nn's doors as host functions (`SYS__SILICON_FAMILY__RUNS_ON_HOST_THREADS`,
    the CPU families), where nn's base answers launch; a card family's doors are kernels, and launch is its own."""
    for path, text in files.items():
        parts = path.replace('\\', '/').split('/')
        if len(parts) == 3 and parts[0] == 'silicon_families' and parts[2] == 'unit.cuh':
            if (parts[1] == source or _source(files, parts[1]) == source) and _HOST_THREADS.search(text):
                return True
    return False


def _doors(files):
    """-> {sys's door: its signature as the contract's row gives it}, what a family's answer fills."""
    return {name: ('host', _norm(ret), _params(raw)) for ret, name, raw in _DOOR_ROW.findall(files.get(SYS_DOORS_FILE, ''))}


def _owed(family, declared, nn, host_threads):
    """-> {name a family defines: what it answers}. sys's doors under the family's own prefix, and of nn's primitives
    launch alone, where the family's doors are kernels: nn's base answers every other one, and launch where the doors are
    host functions. ONE definition, read by this rule and by the build (`unanswered`)."""
    owed = {}
    for n, sig in declared.items():
        if sig[0] == 'host':
            owed['sys_%s__%s' % (family, n[len('sys__'):])] = n
    if family not in _CPU_FAMILIES and not host_threads and 'nn_base__silicon__launch' in nn:
        owed['nn_%s__silicon__launch' % family] = 'nn_base__silicon__launch'
    return owed


def _answers(parts):
    """The family whose seam this file is part of, or None. ⚖ *"a folder for primitives and one for overrides so
    it is clear what is expected to run and what are performance upgrades"*: a family's answers are the files
    directly in its folder, or in its `primitives/`; `overrides/` holds faster doors, which answer nothing the
    seam asks, so they are not read here."""
    if len(parts) == 3 and parts[0] == 'silicon_families':
        return parts[1]
    if len(parts) == 4 and parts[0] == 'silicon_families' and parts[2] == 'primitives':
        return parts[1]
    return None


# ⭐ A FAMILY BUILT FROM ANOTHER'S SOURCE (⚖ 2026-10-29 *"amd_rocm_base package that hosts the shared code, and is then
#   "inherited" by the specific rocm6 and rocm10 engines"*): its `unit.cuh` names the source's folder as
#   `SYS__SILICON_FAMILY__THIS` — the names its doors carry — and the family it is as `SYS__SILICON_FAMILY__IS`. It answers
#   what that folder defines, under that folder's prefix; the source is held to the seam as a backend of its own.
_BUILT_FROM = re.compile(r'^\s*#define\s+SYS__SILICON_FAMILY__THIS\s+(\w+)', re.M)


def _source(files, family):
    """The folder whose answers `family` is built from: its own, or the one its `unit.cuh` names."""
    m = _BUILT_FROM.search(files.get('silicon_families/%s/unit.cuh' % family, ''))
    return m.group(1) if m else family


def unanswered(files, family):
    """The requests `family` does not define, sorted — empty when it answers every package. The build asks
    this before compiling a family, and skips one that has gaps rather than failing on them. A family built from
    another's source answers what that source defines (▶ `_source`)."""
    declared, nn = _requests(files)
    source = _source(files, family)
    seen = set()
    for path, text in files.items():
        parts = path.replace('\\', '/').split('/')
        if _answers(parts) == source and path.endswith('.cuh'):
            seen.update(n for n, _ in _harvest(text, '{', source))
    return sorted(set(_owed(source, declared, nn, _runs_on_host_threads(files, family))) - seen)


def check(files):
    header = files.get(SPEC_FILE, '')
    declared = {}
    for name, sig in _harvest(header, ';'):
        declared[name] = sig
    if not declared:
        return False, ('examined NOTHING: no `static [__device__] inline ... sys__silicon__*(...);` '
                       'declaration found in %s — the seam has been renamed or moved, so this rule '
                       'cannot vouch for anything' % SPEC_FILE)

    # ⭐ EVERY DOOR IN sys's LIST HAS ITS CALL DECLARED, AND EVERY CALL IS A DOOR: the calls are what this rule holds the
    #   families to, so a door without one would be a door no family is checked on.
    doors = _doors(files)
    calls = {n for n, sig in declared.items() if sig[0] == 'host'}
    if not doors:
        return False, 'examined NOTHING of sys\'s doors: no `X(PKG, …, sys__…, …)` row in %s' % SYS_DOORS_FILE
    if set(doors) != calls:
        return False, ('sys\'s doors and their calls differ: %s without a call declared in %s (or of an object not in '
                       '_DOOR_OBJECTS), %s declared and not a door'
                       % (', '.join(sorted(set(doors) - calls)) or 'none', SPEC_FILE,
                          ', '.join(sorted(calls - set(doors))) or 'none'))
    # ⛳ A CALL TAKES THE FAMILY, THEN THE DOOR'S OWN PARAMETERS; what it answers may be the door's made plainer
    #   (`sys__device__bind` answers the door's 1 as true).
    for name in sorted(calls):
        params = declared[name][2]
        if not params or params[0] != 'sys__silicon_family__id' or params[1:] != doors[name][2]:
            return False, ('%s is declared as %s, and its door takes %s: a call takes the family, then the door\'s own'
                           % (name, _spell(declared[name]), _spell(doors[name])))

    backends = {}
    # nn's requests: the arithmetic, which every family owes — the host's too, because the program compiles
    # nn's bodies — and the launch, which a card family owes
    math_verbs = {n: sig for n, sig in _harvest(files.get(NN_SPEC_FILE, ''), ';') if n.startswith('nn_base__silicon__')}
    if not math_verbs:
        return False, ('examined NOTHING of nn: no `nn_base__silicon__*` declaration in %s — the arithmetic nn asks '
                       'for has moved or been renamed' % NN_SPEC_FILE)
    # ⭐ nn's OWN ANSWERS ARE THE DECLARATIONS' DEFINITIONS, TO THE LETTER: in C++ a definition whose parameters drifted is a
    #   second function, and every family that takes the base would call the declared one, defined nowhere.
    based = dict(_harvest(files.get(NN_BASE_FILE, ''), '{'))
    unbased = sorted(n for n in math_verbs if n not in based)
    if unbased:
        return False, 'nn declares %s and %s defines none of them' % (', '.join(unbased), NN_BASE_FILE)
    for n, sig in sorted(math_verbs.items()):
        if based[n] != sig:
            return False, '%s: %s declares %s, %s defines %s' % (n, NN_SPEC_FILE, _spell(sig), NN_BASE_FILE, _spell(based[n]))
    for path, text in files.items():
        parts = path.replace('\\', '/').split('/')
        if not path.endswith('.cuh'):
            continue
        # ⭐ A SILICON FAMILY IS A FOLDER OF THE TREE'S `silicon_families/`, and everything it defines is in
        #   the files directly inside it or in its `primitives/` (▶ `_answers`). The evaluator's own primitives sit in sys's cpu/silicon/, beside
        #   the seam's declaration, and are a different kind of backend (below).
        if _answers(parts) is not None:
            backends.setdefault(_answers(parts), []).extend(_harvest(text, '{', _answers(parts)))
        elif parts[:4] == ['packages', 'sys', 'cpu', 'silicon'] and parts[-1] in HOST_PRIMITIVES:
            backends.setdefault(_EVALUATOR, []).extend(_harvest(text, '{'))
    # a family built from another's source is that source's answers, which are held to the seam as their own backend
    #   (▶ `_source`): its folder holds its cards and its unit, not answers of its own
    built_from = {b: _source(files, b) for b in backends if b != _EVALUATOR and _source(files, b) != b}
    for b, src in built_from.items():
        if src not in backends:
            return False, '%s is built from %s, and silicon_families/%s/ defines nothing' % (b, src, src)
        del backends[b]
    if not [b for b in backends if b != _EVALUATOR]:
        return False, ('examined NOTHING: no family folder found under silicon_families/ '
                       '(%d verbs declared, 0 implementations to compare them against)' % len(declared))

    # ⭐⭐⭐ TWO KINDS OF BACKEND, AND THE SEAM ALWAYS HAD BOTH HALVES.
    # ⚖ RULED 2026-09-23: *"sys and the evaluator go host."*
    #   THE EVALUATOR'S PRIMITIVES (sys's cpu/silicon/) owe the seam's device verbs — the atomics, the
    #   worker identity, the arithmetic — HOST-scoped, because on a CPU the "device" side IS the host. They
    #   must NOT define the card doors: those are a family's.
    #   A SILICON FAMILY owes sys's doors, each under its own prefix — `sys_<family>__memory__allocate` — and nn's
    #   launch where its doors are kernels; nn's other primitives it answers where its silicon does them its own way,
    #   `nn_<family>__silicon__<p>`, `__device__` on a card, each held to the signature of nn's base, which answers the rest.
    # ⛳ AND THE SCOPE FLIP IS THE POINT, NOT AN EXEMPTION: a device verb defined `__device__` among the
    #   evaluator's primitives would not compile for a CPU at all, so requiring HOST scope there is a
    #   stricter check than the card families get, not a looser one.
    problems = []
    skipped = []
    compared = 0
    device_side = {n for n, sig in declared.items() if sig[0] == 'device'}
    host_side   = set(declared) - device_side
    for backend in sorted(backends):
        seen = {}
        for name, sig in backends[backend]:
            if name in seen:
                problems.append('%s defines %s twice' % (backend, name))
            seen[name] = sig

        if backend == _EVALUATOR:
            owed = device_side
            forbidden = sorted(host_side & set(seen))
            if forbidden:
                problems.append('the evaluator\'s primitives define the CARD\'s doors %s — those are a '
                                'silicon family\'s' % ', '.join(forbidden))
            missing = sorted(owed - set(seen))
        else:
            # ⭐ sys's door calls are spelled `sys__<object>__<method>` and take the family first; a family defines the
            #   same `<object>__<method>` as `sys_<family>__<object>__<method>`, with that first parameter taken off — the
            #   family IS it.
            prefixed = {}
            for n in host_side:
                prefixed['sys_%s__%s' % (backend, n[len('sys__'):])] = n
            # ⭐ nn's PRIMITIVES A FAMILY ANSWERS ITSELF, `nn_<family>__silicon__<p>`, each held to nn's base's signature;
            #   it owes launch alone, where its doors are kernels (▶ `_owed`).
            answers = {}
            for n in seen:
                if n.startswith('nn_%s__silicon__' % backend):
                    answers[n] = 'nn_base__silicon__' + n[len('nn_%s__silicon__' % backend):]
            owed = set()
            missing = sorted(set(_owed(backend, declared, math_verbs, _runs_on_host_threads(files, backend))) - set(seen))
            extra = sorted(set(seen) - set(declared) - set(prefixed) - set(answers))
            if extra:
                problems.append('%s defines undeclared %s' % (backend, ', '.join(extra)))
            for answer, base in sorted(answers.items()):
                if base not in math_verbs:
                    problems.append('%s defines %s, and nn has no primitive %s' % (backend, answer, base[len('nn_base__silicon__'):]))
                    continue
                compared += 1
                if math_verbs[base] != seen[answer]:
                    problems.append('%s %s: nn\'s base says %s, the family says %s'
                                    % (backend, answer, _spell(math_verbs[base]), _spell(seen[answer])))
            for pref, pub in sorted(prefixed.items()):
                if pref in seen:
                    compared += 1
                    if doors[pub] != seen[pref]:
                        problems.append('%s %s: the door says %s for %s, family says %s'
                                        % (backend, pref, _spell(doors[pub]), pub, _spell(seen[pref])))
        # ⭐ A CARD FAMILY WITH GAPS IS SKIPPED BY THE BUILD, NOT A BROKEN TREE. ⚖ *"can we skip that family
        #   without collapsing the build (and maybe log that the function x was missing)?"* So its gaps are
        #   reported here and do not fail the rule; what it DOES define is still held to the signatures.
        #   ⛔ The evaluator and a family that runs on the host are compiled into the program itself, so a
        #   gap there is a program that does not build, and fails.
        if missing and backend != _EVALUATOR and backend not in _CPU_FAMILIES:
            skipped.append('%s (does not answer %s)' % (backend, ', '.join(missing)))
        elif missing:
            problems.append('%s does not define %s' % (backend, ', '.join(missing)))

        for name in sorted(owed & set(seen)):
            compared += 1
            want = declared[name] if name in declared else math_verbs[name]
            # Among the evaluator's primitives, and in a family that runs on the host, the device set is
            # HOST-scoped — that is the whole port. Everything else must still match to the letter.
            if (backend == _EVALUATOR or backend in _CPU_FAMILIES) and want[0] == 'device':
                want = ('host',) + tuple(want[1:])
            if want != seen[name]:
                problems.append('%s %s: header says %s, backend says %s'
                                % (backend, name, _spell(want), _spell(seen[name])))
    if compared == 0:
        return False, ('examined NOTHING: %d verbs declared, %d backend(s), 0 signature pairs compared'
                       % (len(declared), len(backends)))

    sides = {'device': 0, 'host': 0}
    for sig in declared.values():
        sides[sig[0]] += 1
    # ⛳ BOTH SIDES COUNTED SEPARATELY, because the way this rule was blind before was that one side's
    # count read like the whole seam's. A number that cannot distinguish 10 verbs from 22 is not a
    # liveness signal, it is a number that happened to be true of the part the regex could see.
    if not sides['host'] or not sides['device']:
        return False, ('examined ONE SIDE ONLY: %d device verbs and %d host verbs declared. The seam has '
                       'both, so a zero here means the regex stopped matching a whole side rather than '
                       'that a side went away' % (sides['device'], sides['host']))

    detail = ('%d verbs declared in %s (%d device, %d host) and %d in nn\'s %s; backends %s; %d definitions '
              'found, %d signature pairs compared, scope included'
              % (len(declared), SPEC_FILE.split('/')[-1], sides['device'], sides['host'],
                 len(math_verbs), NN_SPEC_FILE.split('/')[-1],
                 '+'.join(sorted(backends)), sum(len(v) for v in backends.values()), compared))
    if problems:
        return False, detail + ' — ' + '; '.join(problems)
    if skipped:
        return True, detail + ' — every signature identical; the build SKIPS ' + '; '.join(skipped)
    return True, detail + ' — every backend set equal to the declared set, every signature identical'


def falsify(files):
    """Parameter-type drift in one backend: exactly the kind the header MEASURED as uncaught."""
    files = dict(files)
    path = 'silicon_families/amd_rocm_base/nn.cuh'
    text = files[path]
    broken = re.sub(r'(nn_amd_rocm_base__silicon__expf\s*\()\s*float\b', r'\1double', text, count=1)
    assert broken != text, 'falsify() did not bite — expf has moved'
    files[path] = broken
    return files
