"""THE COMPOSER — text in, a program in the engine's heap out.

⚖ ARCHITECT: *"the composer is beyond the engine's eval apply loop, we emit our own in python and we
simply expose a entry point in c where you can start an execution specifying a bindings address and a
list ... our way is just a python convenience wrapper on top of the basics that remain accesible in c."*

So this file is a convenience and nothing more: everything it does, a C caller can do through the same two
doors it uses — `create_executable` and `execute`. What it adds is the part a person wants and a machine
does not care about: writing `(+ 1 2)` instead of naming kinds, verbs and symbol numbers by hand.

── WHAT IT IS FOR, AND WHAT IT IS NOT ──────────────────────────────────────────────────────────────
It is the engine's front end, and the runtime writes each model with it: any verb the built engine publishes
can be named — the language's, `nn`'s and a model package's (`ai_qwen_3__…`, `ai_z__glm_5_3__…`) — so what is
written here is a model's forward pass as much as any other lisp program.

── HOW A PROGRAM IS BUILT ──────────────────────────────────────────────────────────────────────────
Bottom up, one crossing per form. A form's cells are made first — numbers, names, and the CELLS that the
inner forms came back as — and then the form itself is one call. Nesting is putting one answer into the
next call's cells.
⛔ AND EACH PIECE IS GIVEN BACK AS IT GOES IN. `create_executable` takes nothing — it holds what it was
handed on its own account — so the hold this composer got when it built an inner form is still its own and
goes back at the moment that form is placed. What comes back holds everything under it, so the caller of
`compose` still releases exactly one thing.

── WHAT IS LOWERED HERE, AND WHY IT HAS TO BE ──────────────────────────────────────────────────────
    (if c a b)              the arms are QUOTED, because the scan must not reduce both of them
    (let ((n v) ...) b ...) becomes `(sys__let env 'n v ... '(begin b ...))`
    (set! n v)              becomes `(sys__closure_bindings__set env 'n v)` — the name quoted, the value not
    (defun (f a) b ...)     becomes `(sys__defun env 'f '(a) '(begin b ...))`
    (=> s1 s2 ... sn)       becomes nesting, each step's answer the next step's first argument — or where the step
                            writes `_`, there: `(=> (f a) (g b _))` becomes `(g b (f a))`, as Racket's `~>` threads;
                            `(=> (f a) (_ b))` becomes `(funcall (f a) b)`, the answer the procedure called
    (define n v)            becomes `(if (sys__closure_bindings__define env 'n v) 'n #f)` — set where the name has a binding,
                            made where it has none (NN-193), answering the name as the tool's REPL does
    (define (f a) b ...)    becomes the `defun` of it, answering `f`
    a let or a procedure    whose body defines a name binds it first, to nil — `(let ((x 1)) (define y 2) …)` becomes
                            `(let ((x 1) (y nil)) …)` — so the definition is the frame's and ends with it (SICP 4.1.6)
    (while c b ...)         becomes `(sys__while 'c '(begin b ...))` — the test and the body quoted as `if`'s arms
                            are; a `while` written with them quoted already is passed through as it is
    (and a b ...)           becomes `(if a '(and b ...) '#f)`, `(or a b ...)` `(if a '#t '(or b ...))`, the last part
                            `(if z '#t '#f)` — every part a truth, as `if` refuses any other test
    (let (a (b 2)) ...)     a bare name binds nil, as Common Lisp's `let` binds it to NIL
    (> a b), (= a b)        become `(< b a)` over `a` and `b` bound in order, and `(eq? a b)`
⛳ THE ENVIRONMENT IS AN ARGUMENT TO `let`, `set!` AND `defun`, because it is one to the verbs they become.
A program written here names no environment; the composer writes 0 into that cell, which those verbs read as
the environment of whatever computation runs the form (▶ `_env_cell`).
⛳ AND A BODY OF SEVERAL FORMS IS WRAPPED IN A `begin`, because those verbs take ONE body and a sequence
needs a head or there is nothing to apply.
"""
import re

# The words a program writes, and the verbs they publish as. ⛳ A PROGRAM MAY ALSO WRITE THE PUBLISHED
# SPELLING — `sys__add` works wherever `+` does — so this table is sugar and never a gate: a name it does
# not know is looked for among the published verbs before it is treated as a name to read.
SURFACE = {
    "+": "sys__add",
    "-": "sys__subtract",
    "*": "sys__multiply",
    "quotient": "sys__int__quotient",
    "remainder": "sys__int__remainder",
    "<": "sys__less_than",
    "eq?": "sys__eq",
    "if": "sys__if",
    "begin": "sys__begin",
    "prog1": "sys__prog1",
    "begin0": "sys__prog1",              # Racket's spelling of prog1, beside Scheme's `begin`
    "clone": "sys__list__clone",
    "type": "sys__object__type",
    "create": "sys__object__create",
    "register-get": "sys__system_register__get",
    "register-set": "sys__system_register__set",
    "add-bindings": "sys__closure_bindings__add",
    "remove-bindings": "sys__closure_bindings__remove",
    "unquote": "sys__unquote", "while": "sys__while", "funcall": "sys__funcall",
    "nth": "sys__node_array__get",
}

# What the composer lowers itself rather than passing through. Three of them take the environment as their
# first argument, so a program does not write one; `if` is here for a different reason — its arms are
# QUOTED, and a program that wrote them quoted would be writing down what the engine requires rather than
# what it means.
# ⛳ THE SPELLING A PROGRAM WRITES -> THE `_lower_*` THAT HANDLES IT. A table, because a method name
# derived by stripping punctuation cannot name `=>` — and a table says what a derivation only implies.
LOWERED = {"let": "let", "set!": "set", "defun": "defun", "if": "if", "=>": "thread", "define": "define",
           "while": "while", "and": "and", "or": "or", ">": "greater", "=": "equal"}

# ⚖ 2026-11-15 *"users should not do an unquote, it is reserved from the engine. they can only add a binding"* (NN-193):
#   what binds by hand and runs a quoted form is the engine's and the runtime's — a `let` and the seats' views bind with
#   them — and a person's text at a prompt is refused them; `define` and `let` are a program's ways to bind a name. The
#   runtime's composer refuses nothing (`Composer.refused` empty); silvann_base_repl sets this one.
#   The verbs `define` and `defun` lower to are refused by name too: written by hand they skip the composer's frame rule
#   (▶ `_defined_here`), so a definition inside a `let` would outlive it.
REFUSED_AT_A_PROMPT = frozenset({"add-bindings", "sys__closure_bindings__add", "remove-bindings", "sys__closure_bindings__remove",
                                 "unquote", "sys__unquote", "sys__closure_bindings__define", "sys__defun"})


# The two truths, written as a value rather than a name: `#t` and `#f` are what a program hands a switch —
# `(sys__garbage_collection__manual #t)` (▶ sys's `garbage_collection__header.cuh`).
TRUTH = {"#t": "sys__value_true", "#f": "sys__value_false", "nil": "sys__value_null"}

# a text literal (a tool form's: ▶ tools.py), a lone `"` (a text never closed), the parentheses, the quote, a name
_TOKENS = re.compile(r""""(?:[^"\\]|\\.)*"|"|\(|\)|'|[^\s()'"]+""", re.S)
# the same, and a comment — `;` to the end of its line — which only a source file carries
_SOURCE = re.compile(r""""(?:[^"\\]|\\.)*"|;[^\n]*|"|\(|\)|'|[^\s()'";]+""", re.S)
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\"": "\"", "\\": "\\"}


class Text(str):
    """A text literal as read — `"…"` — which a name never is: a tool form carries them (▶ tools.py); a model's
    program does not."""


def _unescape(body):
    out, i = [], 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            nxt = body[i + 1]
            out.append(_ESCAPES.get(nxt, "\\" + nxt))           # an escape it does not know is kept as written
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _escape(text):
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")


class ComposerError(Exception):
    """A program that cannot be composed, said before anything is built."""


def read(text):
    """Text -> nested lists of atoms. A quote becomes ("quote", <what follows>)."""
    tokens = _TOKENS.findall(text)
    if not tokens:
        raise ComposerError("nothing to compose")
    pos = [0]

    def one():
        if pos[0] >= len(tokens):
            raise ComposerError("the text ends inside a form")
        tok = tokens[pos[0]]
        pos[0] += 1
        if tok == "'":
            return ("quote", one())
        if tok == "(":
            out = []
            while True:
                if pos[0] >= len(tokens):
                    raise ComposerError("a form is never closed")
                if tokens[pos[0]] == ")":
                    pos[0] += 1
                    return out
                out.append(one())
        if tok == ")":
            raise ComposerError("a form is closed that was never opened")
        if tok.startswith('"'):
            if len(tok) < 2 or not tok.endswith('"'):
                raise ComposerError("a text is never closed")
            return Text(_unescape(tok[1:-1]))
        try:
            return int(tok)
        except ValueError:
            pass
        if any(ch.isdigit() for ch in tok) and tok[0] in "+-.0123456789":
            try:
                return float(tok)                    # a real: `0.5`, `1e-05` — a name never starts with a digit
            except ValueError:
                pass
        return tok

    form = one()
    if pos[0] != len(tokens):
        raise ComposerError("there is more text after the program")
    return form


def read_all(text):
    """A source file -> its top-level forms, in order. A `;` starts a comment that runs to the end of its line (not
    one inside a text)."""
    tokens = [t for t in _SOURCE.findall(text) if not t.startswith(";")]
    forms, depth, start = [], 0, 0
    for i, tok in enumerate(tokens):
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
            if depth < 0:
                raise ComposerError("a form is closed that was never opened")
        if depth == 0 and tok != "'":
            forms.append(read("".join(t if t == "'" else t + " " for t in tokens[start:i + 1])))   # a quote joined to its form
            start = i + 1
    if depth != 0:
        raise ComposerError("the source ends inside a form")
    return forms


def to_text(node):
    """A read form back into text, one line — what `read` would read again."""
    if isinstance(node, tuple) and node and node[0] == "quote":
        return "'" + to_text(node[1])
    if isinstance(node, list):
        return "(" + " ".join(to_text(n) for n in node) + ")"
    if isinstance(node, Text):
        return '"' + _escape(node) + '"'
    return repr(node) if isinstance(node, float) else str(node)


class Composer:
    """Composes against one engine and one environment.

    ⛳ THE SYMBOL NUMBERS ARE THE MACHINE'S, NOT THIS OBJECT'S. The engine deals one per name the first
    time any composer asks, and never gives it back (`packages/sys/cpu/symbol.cuh`), so two composers on one
    machine agree on every name. What this object keeps is a cache, which saves a crossing per mention.
    ⛔ SO A NUMBER CAN BE LARGER THAN THE ENVIRONMENT IS WIDE — another composer's names sit below these.
    `symbols` says how wide an environment would have to be to hold every name here by number, and `names`
    how many names there are.
    ⚖ AND A NAME WHOSE NUMBER DOES NOT FIT IS SPELLED: *"the dictionary is used for the values known at
    compile time/binding time"* was said of the array, and the cutoff is the width of the environment this
    composer writes for (⚖ *"env width"*). Such a name's cell holds the interned string instead, and the
    environment finds it in the dictionary behind its hatch. With no environment, the cutoff is the widest
    an environment can be.
    """

    def __init__(self, engine, env=None):
        self.e = engine
        self.env = env
        self.kinds = engine.kinds()
        self.verbs = engine.verbs()
        # the names packages publish for their numbers (nn__vector__datatype__fp16 …): written as the number they stand for
        self.constants = engine.constants()
        self._symbols = {}
        self._strings = {}
        self.width = engine.bindings_symbols(env) if env else engine.BINDINGS_WIDTH_MAX
        if self.width == 0:
            raise ComposerError("the environment this composer was given is not one")
        self.refused = frozenset()       # heads this composer refuses — a person's prompt's: ▶ REFUSED_AT_A_PROMPT

    # ── the pieces a cell is made of ────────────────────────────────────────────────────────────────
    def symbol(self, name):
        """The number this name is known by on the machine — asked of the engine the first time this
        composer meets it."""
        if name not in self._symbols:
            self._symbols[name], self._strings[name] = self.e.intern_string(name)
        return self._symbols[name]

    def spelled(self, name):
        """Whether this name's cells hold its string rather than its number — its number does not fit."""
        return self.symbol(name) >= self.width

    @property
    def names(self):
        """How many distinct names the programs composed so far have used."""
        return len(self._symbols)

    @property
    def symbols(self):
        """How wide an environment would have to be to hold every name composed so far by number: one past
        the largest."""
        return max(self._symbols.values()) + 1 if self._symbols else 0

    def _verb_named(self, word):
        spelling = SURFACE.get(word, word)
        return self.verbs.get(spelling)

    def _cell_verb(self, word):
        return (self.kinds["sys__standard"], self._verb_named(word), 0)

    @property
    def _counted(self):
        """The kinds whose cell holds what it names — `sys__heap_node__carries_reference`, derived from the
        published table rather than typed, so a new one arrives here without this file learning its name.

        ⛔ AND THERE IS NO `if k in self.kinds` GUARD, WHICH THERE WAS UNTIL IT COST A DAY. The guard
        made a name this table does not carry into a SILENTLY SMALLER SET rather than an error — so when
        the published spellings gained their package prefix, every name here missed, this set came back
        EMPTY, and `_emit` released nothing. The suite did not fail where the names are; it failed 200
        programs later, as a pool running out.
        ⇒ ★ A LOOKUP THAT TOLERATES A NAME IT DOES NOT KNOW CANNOT TELL A NEW KIND FROM A TYPO, and the
        thing it was protecting against — a kind that is not published yet — is not a thing this suite
        ever meets. A KeyError here names the row to fix."""
        return {self.kinds[k] for k in ("sys__object_reference", "sys__quoted_list",
                                        "sys__procedure_reference", "sys__quoted_array")}

    def _cell_int(self, n):
        """An int as the engine holds one: 64 bits, a negative number its two's complement — what `(- 0 n)` leaves,
        and what the int verbs read signed."""
        if not -(1 << 63) <= n < (1 << 64):
            raise ValueError("the integer %d does not fit 64 bits" % n)
        return (self.kinds["sys__value_int"], 0, n & 0xFFFFFFFFFFFFFFFF)

    def _cell_float(self, x):
        """A real as the engine holds one: its float64 bits in the value word."""
        import struct
        return (self.kinds["sys__value_float"], 0, struct.unpack("<Q", struct.pack("<d", float(x)))[0])

    def _cell_name(self, name):
        if self.spelled(name):
            return (self.kinds["sys__string_binding_reference"], 0, self._strings[name])
        return (self.kinds["sys__binding_reference"], 0, self.symbol(name))

    def _cell_quoted_name(self, name):
        if self.spelled(name):
            return (self.kinds["sys__quoted_string_name"], 0, self._strings[name])
        return (self.kinds["sys__quoted_name"], 0, self.symbol(name))

    def _quoted(self, cell):
        """The same reference, left alone by the scan. ⚖ ARCHITECT: *"the default list is executable and
        you only quote the wrapper."* So quoting is a tag on the cell and never a copy."""
        return (self.kinds["sys__quoted_list"], 0, cell[2])

    def _emit(self, cells):
        """One form, one crossing — and the pieces are given back as they go in.

        ⛔⛔ `create_executable` TAKES NOTHING. It holds what it was handed on its own account, so the hold
        this composer got when it built an inner form is still this composer's and has to go back here.
        ⚖ ARCHITECT: *"make them agree, create_executable should not consume."* ⇒ what comes back holds
        everything under it, and the caller of `compose` releases exactly one thing, as before.
        ⛳ EACH OBJECT APPEARS ONCE PER FORM, which is what makes one release each correct: `_quoted`
        RETAGS a cell rather than copying it, so quoting a form does not put a second reference to it in
        the same list."""
        cells = list(cells)
        got = self.e.create_executable(cells)
        for kind, _verb, value in cells:
            if kind in self._counted:
                self.e.release(value)
        return got

    # ── the program ─────────────────────────────────────────────────────────────────────────────────
    def compose(self, text):
        """Compose one program and answer the cell that names it. The caller releases that cell's value
        when it is done, and everything under it goes with it."""
        return self._form(read(text) if isinstance(text, str) else text)

    def _body(self, forms):
        """One form, or several wrapped in a `begin` — the verbs that take a body take exactly one.
        ⛔ A BODY THAT IS ONE BARE VALUE IS WRAPPED TOO, for `if`'s reason below: the body is quoted, and a quoted
        name or number is not a list — `(let ((e EPSILON)) e)` answered nothing and raised a fault."""
        if not forms:
            raise ComposerError("a body with nothing in it")
        if len(forms) == 1:
            return self._form(forms[0] if isinstance(forms[0], list) else ["begin", forms[0]])
        return self._emit([self._cell_verb("begin")] + [self._form(f) for f in forms])

    def _form(self, node):
        if isinstance(node, int):
            return self._cell_int(node)
        if isinstance(node, float):
            return self._cell_float(node)
        if isinstance(node, Text):
            raise ComposerError("a text reaches the engine only where a tool form lowers it (▶ tools.py), not in a program")
        if isinstance(node, str) and node in TRUTH:
            return (self.kinds[TRUTH[node]], 0, 0)
        if isinstance(node, str) and node in self.constants:
            return self._cell_int(self.constants[node])
        if isinstance(node, str):
            return self._cell_name(node)
        if isinstance(node, tuple) and node and node[0] == "quote":
            what = node[1]
            if isinstance(what, str):
                return self._cell_quoted_name(what)
            return self._quoted(self._form(what))
        if not isinstance(node, list):
            raise ComposerError("a form that is neither a number, a name nor a list")
        if not node:
            raise ComposerError("an empty form")

        head = node[0]
        if head == "quote" and len(node) == 2:          # (quote x), the spelling `'x` is read from
            return self._form(("quote", node[1]))
        if isinstance(head, str) and head in self.refused:
            raise ComposerError("%s is the engine's and the runtime's, not a program's here: (define name value) defines "
                                "a name, (let ((name value)) …) binds one for its body" % head)
        if head in ("+", "-", "*") and len(node) > 3:   # (+ a b c …) is (+ (+ a b) c …), left to right as the tool's:
            return self._form([head, node[:3]] + node[3:])   # the verbs take two
        if isinstance(head, str) and head in LOWERED:
            return getattr(self, "_lower_" + LOWERED[head])(node)
        if isinstance(head, str) and self._verb_named(head) is not None:
            return self._emit([self._cell_verb(head)] + [self._form(a) for a in node[1:]])
        # ⭐ ANYTHING ELSE AT THE HEAD IS A CALL, and it is written exactly as it is read: a name the
        #   evaluator resolves, and the arguments after it. That is how a procedure calls itself.
        return self._emit([self._form(head)] + [self._form(a) for a in node[1:]])

    # ── the five the composer lowers ────────────────────────────────────────────────────────────────
    def _env_cell(self):
        """⭐ 0: THE ENVIRONMENT OF WHATEVER COMPUTATION RUNS THE FORM — `let`, `set!` and `defun` resolve it from their
        computing base. Not this composer's own environment: a closure form composed here and handed to another worker would
        bind into the HOST's names there, and read its own, where nothing was bound. On the host it is the same one."""
        if self.env is None:
            raise ComposerError("this form needs an environment and the composer was given none")
        return self._cell_int(0)

    def _lower_let(self, node):
        """`(let ((name value) …) body …)` — and a binding that is a bare name binds it to nil: `(let (a (b 2)) …)` is
        `(let ((a nil) (b 2)) …)`, Common Lisp's `let`. ⚖ 2026-12-04 *"bare names in let … if they cannot be bound to
        null bind them to 0"*: nil can, and a nil read as a test is refused, so a name used before it is set says so."""
        if len(node) < 3 or not isinstance(node[1], list):
            raise ComposerError("a let is (let ((name value) ...) body ...)")
        pairs = [[b, "nil"] if isinstance(b, str) and not isinstance(b, Text) else b for b in node[1]]
        cells = [self._cell_verb("sys__let"), self._env_cell()]
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
                raise ComposerError("a let binding is (name value) or a name")
            cells.append(self._cell_quoted_name(pair[0]))
            cells.append(self._form(pair[1]))
        own, defined = {pair[0] for pair in pairs}, []
        for form in node[2:]:
            self._defined_here(form, defined)
        for name in defined:                   # the body's definitions, the let's: bound to nil until they run
            if name not in own:
                cells.append(self._cell_quoted_name(name))
                cells.append(self._form("nil"))
        cells.append(self._quoted(self._body(node[2:])))
        return self._emit(cells)

    def _lower_if(self, node):
        """`(if test then else)` — the arms quoted, so the scan reduces the test and leaves both of them.

        ⛔ AN ARM THAT IS NOT A FORM IS WRAPPED IN ONE, and that is not a convenience: quoting is a tag on
        a cell, so tagging a number would say "this integer is a list" and the engine would follow it as
        one. `if` takes quoted LISTS, so an arm that is a bare value becomes `(begin value)`."""
        if len(node) != 4:
            raise ComposerError("an if is (if test then else)")
        arms = [a if isinstance(a, list) else ["begin", a] for a in node[2:4]]
        return self._emit([self._cell_verb("if"), self._form(node[1])] +
                          [self._quoted(self._form(a)) for a in arms])

    def _lower_thread(self, node):
        """`(=> s1 s2 ... sn)` — a chain written flat, LOWERED TO NESTING. Each step's answer becomes the
        FIRST argument of the next, so `(=> (f a) (g b) (h c))` composes as `(h (g (f a) b) c)`.

        ⚖ ARCHITECT: *"implementing tail call => can improve the result significantly, maybe resorting
        to 5 lists in total per layer like `(=>(attention) (ffn))`"*, and earlier: *"we can write an
        opcode that on a `(cascade f1 f2 f3 f4)` it executes the cdr and then moves the first element of
        the resulting list into the second position."*

        ⛔⛔ AND IT IS NOT AN OPCODE, WHICH IS THE WHOLE POINT OF THIS METHOD. `MEASURED`
        before writing one, 40 chains of 5 steps:
        ```
          flat, named intermediates + set!    1766 us/chain    353 us/step
          NESTED                               599 us/chain    120 us/step   2.95x cheaper
        ```
        120 us/step IS the bare-list rate (`NN-18`), so **a nested chain already costs ONE LIST PER STEP
        and nothing more — the evaluator threads at the floor.** It has always done so: the scan reduces
        an inner form and writes its answer into the enclosing form's argument slot, which is exactly
        what a threading verb would do.
        ⇒ ★★ A `=>` VERB WOULD HAVE BEEN STRICTLY WORSE. Rewriting `(=> ...)` step by step costs one
        RE-APPLICATION of `=>` per element on top of each element's own list — a verb cannot evaluate,
        so every step has to go back through the scan. The construct that looked like the optimisation
        was the one the engine was already doing for free.
        ⇒ ⭐ SO WHAT `=>` BUYS IS **NOTATION AND NOTHING ELSE**, and it buys it at exactly zero: this
        lowering emits the same cells a reader would have hand-nested. The 2.95x is real and is against
        the spelling the layer program uses TODAY — named intermediates threaded through `let` — not
        against nesting.
        ⛳ A BARE NAME IS A CALL ON THE ANSWER ALONE (`(=> a b c)` -> `(c (b (a)))`), which is the
        architect's `(=> attention_tq8 attention_tq4 attention_fp32 vector_add)`: those steps take what
        the previous one made and whatever else they read from their bindings.
        ⭐ A STEP THAT WRITES `_` TAKES THE ANSWER THERE instead of first — `(=> (f a) (g b _ c))` is
        `(g b (f a) c)` — as Racket's threading `~>` does (⚖ 2026-12-04 *"_ in => is ideal if it is an
        established method"*). One `_` a step: a second would compute the step before it twice. In the
        step's verb, `(_ a b)`, the answer is the procedure called — `(funcall answer a b)` — so a step can
        call what the one before it chose: `(=> (if int8 'int8_compute 'cpu_compute) (_ x experts))`.
        ⛳ A FIRST STEP THAT IS A VALUE — a number, a text, a quoted datum (`'inc`) — is the value the chain starts from;
        a bare name there is a call, as in any step."""
        if len(node) < 3:
            raise ComposerError("a => is (=> step step ...) with at least two steps")
        first = node[1]
        inner = [first] if isinstance(first, str) and not isinstance(first, Text) else first
        for step in node[2:]:
            if isinstance(step, list):
                if not step:
                    raise ComposerError("a => step cannot be an empty form")
                holes = [i for i, a in enumerate(step) if a == "_"]
                if len(holes) > 1:
                    raise ComposerError("a => step takes one _, not %d" % len(holes))
                if holes and holes[0] == 0:          # the answer is the procedure: `(_ a b)` is `(funcall answer a b)`
                    inner = ["funcall", inner] + step[1:]
                else:
                    inner = (step[:holes[0]] + [inner] + step[holes[0] + 1:]) if holes else [step[0], inner] + step[1:]
            elif isinstance(step, str):
                inner = [step, inner]
            else:
                raise ComposerError("a => step is a form or a name")
        return self._form(inner)

    def _lower_set(self, node):
        if len(node) != 3 or not isinstance(node[1], str):
            raise ComposerError("a set! is (set! name value)")
        return self._emit([self._cell_verb("sys__closure_bindings__set"), self._env_cell(),
                           self._cell_quoted_name(node[1]), self._form(node[2])])

    def _lower_defun(self, node):
        if len(node) < 3 or not isinstance(node[1], list) or not node[1]:
            raise ComposerError("a defun is (defun (name param ...) body ...)")
        name, params = node[1][0], node[1][1:]
        if not isinstance(name, str) or any(not isinstance(p, str) for p in params):
            raise ComposerError("a defun's name and parameters are names")
        # ⛔ THE PARAMETERS ARE A QUOTED LIST OF QUOTED NAMES, AND AN EMPTY ONE IS AN EMPTY LIST rather
        #   than nil. `defun` takes quoted lists and refuses anything else, and it is what turns them into
        #   a picture — where an empty list BECOMES nil, which is what a procedure of no parameters holds.
        #   So nil is the right thing inside a procedure and the wrong thing to hand `defun`.
        # ⛳ AND AN EMPTY LIST IS THE ONE SHAPE THE ONE-CROSSING DOOR CANNOT MAKE, because a list of no
        #   cells is refused there — so it is made through the door that takes them one at a time, which
        #   is what that door is still for.
        if params:
            names = self._quoted(self._emit([self._cell_quoted_name(p) for p in params]))
        else:
            empty = self.e.list_create()
            if empty == 0:
                raise ComposerError("the pool would not give an empty parameter list")
            names = (self.kinds["sys__quoted_list"], 0, empty)
        body, defined = node[2:], []
        for form in body:
            self._defined_here(form, defined)
        local = [n for n in defined if n not in params]
        if local:                              # the body's definitions, the call's: a let around the body binds them
            body = [["let", [[n, "nil"] for n in local]] + body]
        return self._emit([self._cell_verb("sys__defun"), self._env_cell(),
                           self._cell_quoted_name(name), names, self._quoted(self._body(body))])

    # ── the forms one syntax shares with the tool's REPL (NN-193) ──────────────────────────────────────
    @staticmethod
    def _defined_here(node, out):
        """The names `node` defines in the frame it runs in, appended to `out` in the order written.
        ⚖ 2026-11-16 *"it works correctly if it is done as a standalone repl function but if it is done in the middle of
        something … i dont know if it is the expected behaviour for SICP"*: SICP's `define` binds in the innermost frame
        — a `let`'s or a procedure's — and the binding ends with it. The engine's scopes are a stack a name, not frames,
        so the frame binds the names its body defines before the body runs (SICP 4.1.6, "scanning out internal
        definitions"), and each `define` then assigns that binding. ⛳ A LET'S BODY AND A PROCEDURE'S ARE FRAMES OF
        THEIR OWN AND ARE NOT ENTERED; a let's values, `begin`, `if`, `while`, `and` and `or` run in this frame and
        are; a quoted form is data."""
        if not isinstance(node, list) or not node:
            return
        head = node[0]
        if head in ("define", "defun") and len(node) > 1:
            target = node[1]
            name = target[0] if isinstance(target, list) and target else target
            if isinstance(name, str) and name not in out:
                out.append(name)
            if not isinstance(target, list):
                for part in node[2:]:
                    Composer._defined_here(part, out)
            return
        if head == "let" and len(node) > 1 and isinstance(node[1], list):
            for pair in node[1]:
                if isinstance(pair, list) and len(pair) == 2:
                    Composer._defined_here(pair[1], out)
            return
        for part in node[1:]:
            Composer._defined_here(part, out)

    def _lower_define(self, node):
        """`(define (f a …) body …)` — a `defun`, answering `f`; `(define n v)` — `sys__closure_bindings__define`, which sets a
        name that has a binding here and makes the binding of one that has none, answering `n` (the tool's REPL answers
        a definition with its name). ⛳ THE NAME AND NOT `#t`, AND `#f` WHERE THE VERB REFUSED: the `if` costs a test."""
        if len(node) >= 3 and isinstance(node[1], list) and node[1] and isinstance(node[1][0], str):
            made = self._lower_defun(["defun"] + node[1:])
            name = node[1][0]
        elif len(node) == 3 and isinstance(node[1], str):
            made = self._emit([self._cell_verb("sys__closure_bindings__define"), self._env_cell(),
                               self._cell_quoted_name(node[1]), self._form(node[2])])
            name = node[1]
        else:
            raise ComposerError("a define is (define name value) or (define (name param ...) body ...)")
        return self._emit([self._cell_verb("if"), made, self._quoted(self._form(["begin", ("quote", name)])),
                           self._quoted(self._form(["begin", "#f"]))])

    def _lower_while(self, node):
        """`(while test body …)` — the test and the body quoted, as `if`'s arms are: `sys__while` runs them again each
        turn. A `while` whose test is quoted already — every program written before NN-193 — is passed through as written.
        It answers `#f`, the test that ended it."""
        if len(node) < 3:
            raise ComposerError("a while is (while test body ...)")
        if isinstance(node[1], tuple) and node[1][:1] == ("quote",):
            return self._emit([self._cell_verb("while")] + [self._form(a) for a in node[1:]])
        test = node[1] if isinstance(node[1], list) else ["begin", node[1]]
        return self._emit([self._cell_verb("while"), self._quoted(self._form(test)), self._quoted(self._body(node[2:]))])

    def _lower_and(self, node):
        """`(and a b …)` — `(if a (and b …) #f)`: the first `#f` ends it, the last part `(if z #t #f)`. Every part is a
        truth — the engine's `if` refuses any other test — the last as well: ⚖ 2026-12-04 *"fix and/or properly"*."""
        rest = node[1:]
        if not rest:
            return self._form(["begin", "#t"])                    # a form, as a program needs one
        if len(rest) == 1:                  # the last part a truth too: `if` refuses any other test
            return self._form(["if", rest[0], "#t", "#f"])
        return self._form(["if", rest[0], ["and"] + rest[1:], "#f"])

    def _lower_or(self, node):
        """`(or a b …)` — `(if a #t (or b …))`: the first `#t` ends it, the last part `(if z #t #f)`, every part a
        truth."""
        rest = node[1:]
        if not rest:
            return self._form(["begin", "#f"])                    # a form, as a program needs one
        if len(rest) == 1:
            return self._form(["if", rest[0], "#t", "#f"])
        return self._form(["if", rest[0], "#t", ["or"] + rest[1:]])

    def _lower_greater(self, node):
        """`(> a b)` — `(< b a)`, with `a` and `b` read in the order written: a `let` binds them first, under names a
        program does not write."""
        if len(node) != 3:
            raise ComposerError("a > is (> a b)")
        return self._form(["let", [["sys__composer__gt_a", node[1]], ["sys__composer__gt_b", node[2]]],
                           ["<", "sys__composer__gt_b", "sys__composer__gt_a"]])

    def _lower_equal(self, node):
        """`(= a b)` — `(eq? a b)`: the same kind and the same value, so `(= 1 1.0)` is `#f`."""
        if len(node) != 3:
            raise ComposerError("an = is (= a b)")
        return self._emit([self._cell_verb("eq?"), self._form(node[1]), self._form(node[2])])

    # ── running one ─────────────────────────────────────────────────────────────────────────────────
    def run(self, text):
        """Compose, execute, and let the program go — which is everything under it too.

        ⛔ A PROGRAM IS USED UP BY RUNNING IT. Evaluation REWRITES the list, so a program that has run is
        not a program any more: to run one twice, compose it twice, or make it a `defun` and call it."""
        cell = self.compose(text)
        try:
            pic = self.e.freeze(cell)          # a program travels as a closure form, and survives its own run
            kind, value = self.e.execute((self.kinds["sys__object_reference"], 0, self.env), pic)
            self.e.release(pic[2])
        finally:
            self.e.release(cell[2])
        return kind, value
