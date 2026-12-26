#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_MACROS_LANGUAGE_CONTRACT__VERBS_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_MACROS_LANGUAGE_CONTRACT__VERBS_CUH

/* This file needs nothing: a macro body names nothing until something expands it. */
/* ── THE WORDS THIS PACKAGE PUBLISHES INTO THE LANGUAGE ──────────────────────────────────────────────
 * One row per verb a program may call, and the same arrangement as the kinds: the package numbers them
 * from zero in its own file and the machinery adds the package id, so two packages cannot collide and
 * neither writes the other's number.
 *
 *     base        this package's own number for the verb — yours, unique only within the package
 *     name        what the verb is called in the language, QUALIFIED BY THE PACKAGE THAT PUBLISHES IT
 *
 * ⛔⛔ AND THE QUALIFICATION IS THE POINT, BECAUSE THE PACKED ID DOES NOT REACH FAR ENOUGH. Two packages
 * cannot collide in the DISPATCH — their verbs are numbered apart and the switch tells them apart without
 * either knowing. But a program does not write a number, it writes a WORD, and two packages both
 * publishing `clone` would collide in the one place the packing never touches: the spelling a composer
 * has to resolve. ⇒ ★ AN ID SEPARATES WHAT THE MACHINE READS; ONLY A NAME SEPARATES WHAT A PERSON WRITES.
 *
 * ⛳ ONE `__` AND NOT TWO, WHICH IS DELIBERATE. A C name is `package__component__verb`, because a reader
 * of the source wants to know which file to open. A program does not have files; it has words. So the
 * published spelling is `package__verb`, and the component stays where it is useful.
 * ⭐ AND HERE IS WHAT "USEFUL" TURNS OUT TO MEAN, now that there is a case on each side of it. `clone`,
 * `type` and `create` drop theirs because `heap_object` names the FILE and the verb is generic — a program
 * cloning something does not care where the code lives. The register's two keep theirs because
 * `system_register` names the SUBJECT: the verb is not "get", it is "get from the system register", and
 * `sys__get` would be a word too general to belong to one container.
 * ⇒ ★ THE TEST IS WHETHER THE COMPONENT IS A PLACE OR A THING. A place is a hint about the source and
 * goes; a thing is part of what the program is saying and stays.
 *
 * ⚠ WHETHER `sys` KEEPS ITS PREFIX IS OPEN, AND BOTH ANSWERS ARE DEFENSIBLE. ⚖ ARCHITECT: *"maybe we can
 * exempt sys, but for sure ai_silvann should."* FOR the exemption: `sys` IS the language, and every lisp
 * writes `(car x)` rather than `(scheme:car x)` — unqualified means the base and qualified means a
 * library, which is what people already expect. AGAINST: an exemption is a rule with a hole in it, and
 * the hole would be in the package most likely to be read as the example.
 * ⚖⚖ RULED S99 — *"sys__ remains for clarity."* The question is CLOSED, not deferred: every published
 * spelling carries the prefix, `sys`'s own included. ⛳ BOTH ARGUMENTS ARE KEPT ABOVE rather than
 * deleted, because the next package's author will meet the same choice and should meet the reasoning
 * rather than only the outcome — and because the one thing that would reopen it is a person writing
 * programs and finding the prefix in the way, which is evidence nobody has yet.
 * ⛳ The earlier holding position was *"lets keep it consistent for now and then we'll decide"*, and the
 * cost asymmetry that made waiting safe is what makes deciding safe now: unqualifying is one line per
 * row, requalifying after programs exist is not.
 *     apply       the wrapper, which has the one shape every published verb has:
 *                 `void (sys__heap_node* base, uint64_t form)` — the second argument is the form's own
 *                 offset in the heap, and the answer goes back INTO the form through
 *                 `sys__opcodes__becomes` rather than out through a return, so the arm the switch
 *                 generates is a call and not an assignment
 *
 * ⚠ AND THE NAME COLUMN IS PUBLISHED SURFACE, WHICH IS SAID HERE RATHER THAN LEFT TO BE NOTICED. The
 * DISPATCH reads the number and the wrapper and discards the spelling, but the spelling leaves the build
 * anyway: `ENGINE__MACHINE__VERB_ROW` in `engine/abi.cuh` gathers these rows into a {spelling, id} table, the C
 * interface publishes it through `engine_abi__verb__count`/`_name`/`_id`, pybind hands it over as `verbs()`,
 * and the composer in `python/silvann_runtime/composer.py` resolves every word a program writes through that
 * map. ⇒ ★ A WORD TYPED IN A TEST REACHES A VERB BY THIS COLUMN AND BY NOTHING ELSE.
 * ⛳ IT IS NOT THE DANGEROUS KIND OF ROW — that one is a method that runs and does nothing, and leaks while
 * every counter balances. A spelling cannot fail; it can only go stale, and it goes stale the moment
 * somebody renames a verb without touching it — which surfaces as a composer that cannot find the word,
 * far from the row that moved.
 * ⛔ NOTHING CHECKS THE THREE AGREE, AND A GATE FOR IT NEEDS NOTHING THIS TREE LACKS. `REASONED`, premise:
 * every row today derives from its neighbours — `sys__<component>__zzpackage_apply_<verb>` pairs with
 * `SYS__<COMPONENT>__<VERB>`, and the spelling is that pair with the component kept or dropped by the PLACE
 * OR THING test above. A checker over the rows is writable now; what it cannot do is guess which of the
 * two spellings a verb wants, so the row stays the place that says.
 *
 * ⛳ AND WHAT A PROGRAM NEEDS IN ORDER TO USE THESE ROWS IS ALREADY PUBLISHED. `type` answers with a kind
 * and `create` takes one, so both need a program to be able to SAY a kind — and it can: every kind's row
 * in `sys__LANGUAGE_CONTRACT__KINDS` (`language_contract__kinds.cuh`) carries the spelling the host
 * binds, so a composer names the kind and gets the same number this package switches on. Every other
 * package's kinds are gathered beside `sys`'s, over `PACKAGE_LIST`, in `language_contract_kinds.cuh`. */
/* The function the dispatch runs for one of these rows: the adapter the bridge made beside the entry the row names
 * (▶ `SYS__ENGINE__ABI__ENTRY`, `SYS__ENGINE__FORM__ENTRY`). */
#define sys__LANGUAGE_CONTRACT__ADAPTER(ENTRY)  ENTRY##_adapter
#define sys__LANGUAGE_CONTRACT__VERBS(X, PKG)                                                                \
    X(PKG, 0, "sys__list__clone",  sys_abi__list__clone,   SYS__LIST__CLONE)                            \
    X(PKG, 1, "sys__object__type",   sys_abi__object__type,  SYS__OBJECT__TYPE)                           \
    X(PKG, 2, "sys__object__create", sys_abi__object__create, SYS__OBJECT__CREATE)                        \
    /* The system register: a row for each thing the whole machine has to reach and no scope may shadow */ \
    /* — the workers, the symbol tables, the settings, the scheduler's queues.                          */ \
    /* Reading and writing a row of the system register. They are published for the reason the register  */ \
    /* exists at all: what a scope cannot own, a program still has to be able to reach — and the only    */ \
    /* way in is these, from the language exactly as from C.                                            */ \
    X(PKG, 3, "sys__system_register__get", sys_abi__system_register__get,                        \
      SYS__SYSTEM_REGISTER__GET)                                                                       \
    X(PKG, 4, "sys__system_register__set", sys_abi__system_register__set,                        \
      SYS__SYSTEM_REGISTER__SET)                                                                             \
    /* The closure bindings: what each name means, scope by scope, in the environment a form runs in.   */ \
    /* Assignment. It is published where reading a name is not, because a program ASKS to assign and     */ \
    /* only MENTIONS a name — so the read is the evaluator's own step and has no caller to be given one. */ \
    X(PKG, 5, "sys__closure_bindings__set", sys_abi__closure_bindings__set,                      \
      SYS__CLOSURE_BINDINGS__SET)                                                                            \
    /* What a first program needs. `let` binds inline and leaves a `sys__closure_bindings__remove` behind */ \
    /* it, and both of those are published on their own too, so a scope is an instruction in the list     */ \
    /* rather than a shape in the evaluator's control flow — whether a program writes it or a `let` does. */ \
    /* ⛳ 11 IS NOT REUSED: a number a program has held must not come to mean a different verb.            */ \
    X(PKG, 6, "sys__closure_bindings__add",    sys_abi__closure_bindings__add,    SYS__CLOSURE_BINDINGS__ADD)    \
    X(PKG, 7, "sys__closure_bindings__remove", sys_abi__closure_bindings__remove, SYS__CLOSURE_BINDINGS__REMOVE) \
    X(PKG, 8, "sys__eq",              sys_abi__eq  ,              SYS__OPCODES__EQ)              \
    X(PKG, 9, "sys__add",             sys_abi__add,               SYS__OPCODES__ADD)             \
    X(PKG, 10, "sys__if",             sys_abi__if,                SYS__OPCODES__IF)              \
    X(PKG, 12, "sys__begin",          sys_abi__begin,           SYS__OPCODES__BEGIN)         \
    /* What a CALL is made of. `prog1` is `begin`'s mirror and exists because a call's value has to      */ \
    /* survive the unbinding that follows it; `defun` binds a name to a procedure, because a defun's     */ \
    /* destination is lexical and there is no table of functions anywhere.                              */ \
    X(PKG, 13, "sys__prog1",          sys_abi__prog1,           SYS__OPCODES__PROG1)         \
    X(PKG, 14, "sys__subtract",            sys_abi__subtract,               SYS__OPCODES__SUB)           \
    X(PKG, 15, "sys__less_than",           sys_abi__less_than,              SYS__OPCODES__LESS)          \
    /* An int's arithmetic: both operands ints, the answer an int, wrapping at 64 bits.                 */ \
    /* ⭐⭐⭐ THE TYPED ARITHMETIC — ⚖ RULED: *"let's simply publish type specific additions, */ \
    /* so sys__int__add and sys__float__add, and add will take the first element, check its type and   */ \
    /* run the add for that type … you are guaranteed to have as an output the same data type as the   */ \
    /* first element."*                                                                                */ \
    /* ⭐⭐ SO THE ASYMMETRY IS THE CONTRACT AND NOT A GAP: *"a float adding an int still works, but an */ \
    /* int adding a float won't."* A float WIDENS its partner, which is lossless; an int would have to */ \
    /* NARROW one, which is not. ⇒ ★ THE DIRECTION THAT KEEPS EVERY BIT IS THE DIRECTION THAT IS       */ \
    /* ALLOWED, and the first operand choosing the domain is what makes that decidable by reading.     */ \
    /* ⛳ AND `sys__add` IS THE WORD A PROGRAM WRITES — it dispatches on the first operand's kind, it  */ \
    /* does not compute, so an int program reduces through `sys__int__add` whatever it was frozen as. */ \
    X(PKG, 25, "sys__int__add",       sys_abi__int__add,               SYS__OPCODES__INT_ADD)       \
    /* A float's arithmetic: the first operand a float, the second a float or an int widened into it.   */ \
    X(PKG, 26, "sys__float__add",     sys_abi__float__add,         SYS__OPCODES__FLOAT_ADD)     \
    X(PKG, 27, "sys__int__subtract",       sys_abi__int__subtract,           SYS__OPCODES__INT_SUB)       \
    X(PKG, 28, "sys__float__subtract",     sys_abi__float__subtract,         SYS__OPCODES__FLOAT_SUB)     \
    X(PKG, 29, "sys__int__less_than",      sys_abi__int__less_than,          SYS__OPCODES__INT_LESS)      \
    X(PKG, 30, "sys__float__less_than",    sys_abi__float__less_than,        SYS__OPCODES__FLOAT_LESS)    \
    /* The product, as the sum: typed by name, or by the first operand's kind. An offset into a table — a row `i` of  */ \
    /* `width` — is a product, which a program walking rows has to write.                                         */ \
    X(PKG, 38, "sys__int__multiply",       sys_abi__int__multiply,           SYS__OPCODES__INT_MUL)       \
    X(PKG, 39, "sys__float__multiply",     sys_abi__float__multiply,         SYS__OPCODES__FLOAT_MUL)     \
    X(PKG, 40, "sys__multiply",            sys_abi__multiply,               SYS__OPCODES__MUL)           \
    X(PKG, 16, "sys__defun",          sys_abi__defun,             SYS__OPCODES__DEFUN)         \
    /* A scope, as one word rather than three forms a program has to place in the right order. It is the   */ \
    /* environment's, beside `set!`, because binding and unbinding is what it does.                        */ \
    X(PKG, 17, "sys__let",            sys_abi__let,            SYS__CLOSURE_BINDINGS__LET)  \
    /* The word that makes the names a dispatch sends (`sys__scheduler__add`, below), and the two that read  */ \
    /* what it answers. A program sends a COPY of its program and a COPY of what its names mean; the worker   */ \
    /* that receives them builds its own of each, so two workers share a snapshot and neither writes anything  */ \
    /* the other reads.                                                                                      */ \
    X(PKG, 18, "sys__closure_bindings__viewonly", sys_abi__closure_bindings__viewonly, SYS__CLOSURE_BINDINGS__VIEWONLY) \
    X(PKG, 20, "sys__answer__ready",         sys_abi__answer__ready, SYS__OPCODES__ANSWER_READY) \
    /* A package stood up: the call of its init in the list of inits the boot evaluates.                */ \
    /* Standing this package up, which is a call in a list the boot evaluates rather than a C entry     */ \
    /* point the boot knows the name of. It is published like any other word because that is how a      */ \
    /* package hands one over, and because a package that wants to run another's init has no other      */ \
    /* way to name it — which is the same reason the list can be asked what has not run yet.            */ \
    X(PKG, 22, "sys__package__init",  sys_abi__package__init,            SYS__PACKAGE__INIT) \
    /* A dictionary: values under keys — the settings, the symbol tables and the bindings are built on  */ \
    /* it.                                                                                              */ \
    /* ⭐⭐⭐ THE DICTIONARY, REACHABLE FROM A PROGRAM — ⚖ *"publish the verbs"*. The settings reader,  */ \
    /* the symbol tables and the bindings all run on it in C, and these rows are what let a program ask */ \
    /* it anything. ⇒ ★ A STRUCTURE EVERY INTERNAL CALLER USES AND NO PROGRAM CAN REACH IS A LIBRARY,   */ \
    /* NOT A LANGUAGE FEATURE.                                                                          */ \
    /* ⚖ WHAT IT WAS PUBLISHED FOR: the dispatch table `nn` publishes and an extension package REWORKS  */ \
    /* — *"by modifying that list it can do code injection"* — keyed on the expert-type enum, *"a       */ \
    /* dictionary so key val is less punitive"*. ⚖ That table is v2; the two verbs stand   */ \
    /* on their own. ⛳ TWO ROWS AND NOT THREE: `sys__object__create` is generic and the dictionary's OBJECTS    */ \
    /* row already names its constructor, so `(create <dictionary>)` needs no row of its own.           */ \
    X(PKG, 23, "sys__dictionary__put", sys_abi__dictionary__put,          SYS__DICTIONARY__PUT) \
    X(PKG, 24, "sys__dictionary__get", sys_abi__dictionary__get,          SYS__DICTIONARY__GET) \
    /* A node array: values in a row, read and written by position — a table of planes, a card's        */ \
    /* answers.                                                                                         */ \
    /* ⭐ AN ELEMENT OF A NODE ARRAY, BY POSITION — what a program reads a card's answer out of when the  */ \
    /* card wrote it into nodes the program made (⚖ *"allocate the return nodes beforehand and send the */ \
    /* node array base address"*): `nn__vector__top_k`'s picks, expert `j` of them.                     */ \
    X(PKG, 31, "sys__node_array__get", sys_abi__node_array__get,         SYS__NODE_ARRAY__GET) \
    /* ⭐ AND ITS MIRROR, THE WRITE — what a boot program fills a table with: ⚖ *"plane table"*, a layer's  */ \
    /* weights as a node array one verb is handed. The array owns what it holds, so storing takes a hold. */ \
    X(PKG, 32, "sys__node_array__set", sys_abi__node_array__set,         SYS__NODE_ARRAY__SET) \
    /* ⭐ AND THE LIST WORD — ⚖ 2026-12-21 *"go with (a), the list word"* · *"ok, node arrays then, no cons for now"* ·    */ \
    /* *"yes sys__node_array__of"*: its arguments' values as a node array, a list of products' entries made at load.    */ \
    X(PKG, 73, "sys__node_array__of", sys_abi__node_array__of,           SYS__NODE_ARRAY__OF) \
    /* A file, read-only, as a handle: what a verb reads an expert's bytes from.                        */ \
    /* ⭐ A FILE, READ-ONLY, AS A HANDLE — ⚖ *"sys door"*: what a boot program names a model's weights on disk */ \
    /* with, so a verb can read an expert that is not in memory. The reading itself is the family's door.  */ \
    X(PKG, 33, "sys__file__open",     sys_abi__file__open,         SYS__FILE__OPEN)        \
    X(PKG, 34, "sys__file__close",    sys_abi__file__close,        SYS__FILE__CLOSE) \
    /* ⭐ WHICH WORKER THIS IS — ⚖ *"every worker has an id that corresponds to its array index in the         */ \
    /* computing_base"*: a computing unit, its computing base and the evaluator that uses both.               */ \
    X(PKG, 35, "sys__worker__id",         sys_abi__worker__id,         SYS__WORKER__ID) \
    /* ⭐ A QUOTED FORM RUN WHERE IT STANDS — what `if` does to the arm it picks, on its own.               */ \
    X(PKG, 36, "sys__unquote",        sys_abi__unquote,           SYS__UNQUOTE) \
    /* ⭐ A LOOP IN ONE FORM — the verb rewrites its own form each turn, so a loop of any length holds what  */ \
    /* one turn holds. As a defun each turn nested inside the last and the heap ran out in ~1600 turns.   */ \
    X(PKG, 37, "sys__while",          sys_abi__while,           SYS__WHILE) \
    /* A card's landing pad: pinned RAM between the card and the machine, in chunks, one way to the     */ \
    /* card and one back.                                                                               */ \
    /* ⭐ A CARD'S LANDING PAD — pinned RAM between the card and the rest of the machine, its chunks up and down, ▶   */ \
    /* `cpu/silicon/pad.cuh` (NN-115).                                                                            */ \
    X(PKG, 41, "sys__pinned_ram_pad__open",      sys_abi__pinned_ram_pad__open,          SYS__PAD__OPEN) \
    X(PKG, 42, "sys__pinned_ram_pad__move",      sys_abi__pinned_ram_pad__move,          SYS__PAD__MOVE) \
    X(PKG, 43, "sys__pinned_ram_pad__close",     sys_abi__pinned_ram_pad__close,         SYS__PAD__CLOSE) \
    /* The garbage collection: an object torn down when its last hold goes — or, in the manual mode,    */ \
    /* held until the thread collects.                                                                  */ \
    /* ⭐ THE MANUAL MODE — a thread's teardowns waiting, and everything waiting done now, ▶              */ \
    /* `cpu/garbage_collection__header.cuh` (NN-151).                                                     */ \
    X(PKG, 44, "sys__garbage_collection__collect", sys_abi__garbage_collection__collect, SYS__GARBAGE_COLLECTION__COLLECT) \
    X(PKG, 45, "sys__garbage_collection__manual",  sys_abi__garbage_collection__manual,  SYS__GARBAGE_COLLECTION__MANUAL) \
    /* A list several workers share, under its lock.                                                     */ \
    /* ⭐ A LIST SEVERAL WORKERS SHARE, under its lock — ▶ `cpu/list__header.cuh`.                           */ \
    X(PKG, 46, "sys__list__shared_append", sys_abi__list__shared_append, SYS__LIST__SHARED_APPEND) \
    X(PKG, 47, "sys__list__shared_take",   sys_abi__list__shared_take,   SYS__LIST__SHARED_TAKE)   \
    X(PKG, 48, "sys__list__shared_length", sys_abi__list__shared_length, SYS__LIST__SHARED_LENGTH) \
    /* The scheduler: computations queued on workers, each into an answer, and a computation going on   */ \
    /* as its next step on another worker.                                                              */ \
    /* ⭐ THE SCHEDULER — work queued on a worker into an answer, and a computation going on as its next     */ \
    /* step once the answers it names are filled, ▶ `cpu/scheduler__header.cuh`.                           */ \
    X(PKG, 49, "sys__scheduler__add",      sys_abi__scheduler__add,      SYS__SCHEDULER__ADD)      \
    X(PKG, 51, "sys__scheduler__continue", sys_abi__scheduler__continue, SYS__SCHEDULER__CONTINUE) \
    /* the dictionary's third door: a key taken out (▶ `cpu/dictionary.cuh`, "WHAT A WRITE CLEARS")         */ \
    X(PKG, 52, "sys__dictionary__remove",  sys_abi__dictionary__remove,        SYS__DICTIONARY__REMOVE) \
    /* a computation moved to a worker — its environment and its program as it stands (▶ `cpu/scheduler__header.cuh`) */ \
    X(PKG, 53, "sys__scheduler__continue_on", sys_abi__scheduler__continue_on, SYS__SCHEDULER__CONTINUE_ON) \
    /* the processes: the one a computation is of, and one killed (▶ `cpu/scheduler__header.cuh`)                    */ \
    X(PKG, 54, "sys__scheduler__pid",         sys_abi__scheduler__pid,         SYS__SCHEDULER__PID)         \
    X(PKG, 55, "sys__scheduler__kill",        sys_abi__scheduler__kill,        SYS__SCHEDULER__KILL)         \
    /* a form run never given up at a slice, and whether this computation may be (▶ `cpu/scheduler__header.cuh`)       */ \
    X(PKG, 56, "sys__scheduler__compute_inline", sys_abi__scheduler__compute_inline,  SYS__SCHEDULER__COMPUTE_INLINE) \
    X(PKG, 57, "sys__scheduler__preemptive",  sys_abi__scheduler__preemptive,  SYS__SCHEDULER__PREEMPTIVE) \
    /* a process asked to stop at the token it is on, and whether the running one has been (▶ `cpu/scheduler__header.cuh`) */ \
    X(PKG, 58, "sys__scheduler__stop",        sys_abi__scheduler__stop,        SYS__SCHEDULER__STOP)        \
    X(PKG, 59, "sys__scheduler__stopped",     sys_abi__scheduler__stopped,     SYS__SCHEDULER__STOPPED)     \
    /* the value an answer came to, waited for — the data's end; and a worker waited for until it is idle — the device's,  */ \
    /* which hands no value over (▶ `cpu/opcodes/opcodes_abi.cuh`)                                                     */ \
    X(PKG, 60, "sys__answer__wait",        sys_abi__answer__wait,         SYS__ANSWER__WAIT)                    \
    X(PKG, 61, "sys__worker__wait_idle",        sys_abi__worker__wait_idle,    SYS__WORKER__WAIT_IDLE)               \
    /* a name assigned where it has a scope here, given its first where it has none — what `define` lowers to (NN-193) */ \
    X(PKG, 62, "sys__closure_bindings__define", sys_abi__closure_bindings__define, SYS__CLOSURE_BINDINGS__DEFINE) \
    /* a procedure chosen as a value, called with the arguments — Common Lisp's `funcall` (▶ `cpu/opcodes/opcodes_abi.cuh`) */ \
    X(PKG, 63, "sys__funcall",                sys_abi__funcall,               SYS__FUNCALL) \
    /* whether this engine was built with a package — a program's choice between its verbs and nn's (▶ opcodes_abi.cuh) */ \
    X(PKG, 64, "sys__package__has",           sys_abi__package__has,           SYS__PACKAGE__HAS) \
    /* whether a name is bound in an environment, and whether this engine has a verb of a name (▶ opcodes_abi.cuh)       */ \
    X(PKG, 65, "sys__closure_bindings__has",    sys_abi__closure_bindings__has,    SYS__CLOSURE_BINDINGS__HAS) \
    /* A verb: a word of the engine's own, compiled into one of its packages — what a program calls by name.             */ \
    X(PKG, 66, "sys__verb__has",              sys_abi__verb__has,              SYS__VERB__HAS) \
    /* A string made from parts, and the name it spells — a generic's conversion named from two datatypes, then called   */ \
    /* with `funcall` (▶ opcodes_abi.cuh)                                                                                  */ \
    X(PKG, 67, "sys__string__concatenate",    sys_abi__string__concatenate,    SYS__STRING__CONCATENATE) \
    X(PKG, 68, "sys__string__to_name",        sys_abi__string__to_name,        SYS__STRING__TO_NAME) \
    X(PKG, 69, "sys__list__position", sys_abi__list__position, SYS__LIST__POSITION) \
    X(PKG, 70, "sys__int__quotient",  sys_abi__int__quotient,  SYS__OPCODES__INT_QUOTIENT) \
    X(PKG, 71, "sys__int__remainder", sys_abi__int__remainder, SYS__OPCODES__INT_REMAINDER) \
    /* An error: what a computation answers where it went wrong, a value like any other, carrying its fault word —    */ \
    /* asked about without a raise (▶ `cpu/error.cuh`, `cpu/opcodes/opcodes_abi.cuh`)                                  */ \
    X(PKG, 72, "sys__error__is",              sys_abi__error__is,              SYS__ERROR__IS) \
    /* Memory outside the heap: a region reserved within the budget the start bound, carved, held in RAM, a file's span  */ \
    /* mapped as one — and what a program may ask of one (▶ `contracts/objects/memory.cuh`, `cpu/opcodes/memory__abi.cuh`) */ \
    X(PKG, 74, "sys__memory__available",      sys_abi__memory__available,      SYS__MEMORY__AVAILABLE) \
    X(PKG, 75, "sys__memory__reserve",        sys_abi__memory__reserve,        SYS__MEMORY__RESERVE) \
    X(PKG, 76, "sys__memory__carve",          sys_abi__memory__carve,          SYS__MEMORY__CARVE) \
    X(PKG, 77, "sys__memory__lock",           sys_abi__memory__lock,           SYS__MEMORY__LOCK) \
    X(PKG, 78, "sys__file__map",              sys_abi__file__map,              SYS__FILE__MAP) \
    X(PKG, 79, "sys__memory__bytes",          sys_abi__memory__bytes,          SYS__MEMORY__BYTES) \
    X(PKG, 80, "sys__memory__worker",         sys_abi__memory__worker,         SYS__MEMORY__WORKER) \
    /* What a model's boot from its program calls (▶ `cpu/opcodes/loader__abi.cuh`): a file's bytes into a region, its     */ \
    /* size, a path's being there, a clock, a number spelled, a refusal in a sentence, a file of text written.            */ \
    X(PKG, 81, "sys__file__read",             sys_abi__file__read,             SYS__FILE__READ) \
    X(PKG, 82, "sys__file__read_rows",        sys_abi__file__read_rows,        SYS__FILE__READ_ROWS) \
    X(PKG, 83, "sys__file__size",             sys_abi__file__size,             SYS__FILE__SIZE) \
    X(PKG, 84, "sys__file__write",            sys_abi__file__write,            SYS__FILE__WRITE) \
    /* A path: a place on the machine's file system, named as a program names a file.                                     */ \
    X(PKG, 85, "sys__path__exists",           sys_abi__path__exists,           SYS__PATH__EXISTS) \
    /* A clock: the machine's monotonic time.                                                                             */ \
    X(PKG, 86, "sys__clock__now_ns",          sys_abi__clock__now_ns,          SYS__CLOCK__NOW_NS) \
    X(PKG, 87, "sys__string__of_int",         sys_abi__string__of_int,         SYS__STRING__OF_INT) \
    X(PKG, 88, "sys__error__refuse",          sys_abi__error__refuse,          SYS__ERROR__REFUSE) \
    /* Strings as values a program works with: two compared, and the verb or binding a text names (▶ opcodes_abi.cuh)     */ \
    X(PKG, 89, "sys__string__equal",          sys_abi__string__equal,          SYS__STRING__EQUAL) \
    X(PKG, 90, "sys__string__less_than",      sys_abi__string__less_than,      SYS__STRING__LESS_THAN) \
    X(PKG, 91, "sys__string__to_verb",        sys_abi__string__to_verb,        SYS__STRING__TO_VERB) \
    /* A node array of any length from a quoted list, each element evaluated: a table longer than twelve operands      */ \
    X(PKG, 92, "sys__node_array__of_list",    sys_abi__node_array__of_list,    SYS__NODE_ARRAY__OF_LIST) \
    /* A host region registered with a card: the card's view of its bytes, a region of its own (▶ cpu/region.cuh)      */ \
    X(PKG, 93, "sys__memory__register",       sys_abi__memory__register,       SYS__MEMORY__REGISTER) \
    /* What a carve of a region can still take, and whether a region's card marks steps (v4 part 3, M4)                 */ \
    X(PKG, 94, "sys__memory__left",           sys_abi__memory__left,           SYS__MEMORY__LEFT) \
    X(PKG, 95, "sys__memory__steps",          sys_abi__memory__steps,          SYS__MEMORY__STEPS) \
    /* A card's verbs' deferred holds released once the card is past them (v4 part 3, M4; ▶ garbage_collection__header) */ \
    X(PKG, 96, "sys__release_defer__release_queue", sys_abi__release_defer__release_queue, SYS__RELEASE_DEFER__RELEASE_QUEUE) \
    /* A model's config read by its program (NN-327): a file's text, a JSON text into values, a type's prefix, numbers   */ \
    X(PKG, 110, "sys__file__read_text",       sys_abi__file__read_text,        SYS__FILE__READ_TEXT) \
    /* A JSON text read into the language's values: a model's config, its objects dictionaries (▶ cpu/json.cuh)         */ \
    X(PKG, 111, "sys__json__parse",           sys_abi__json__parse,            SYS__JSON__PARSE) \
    X(PKG, 112, "sys__string__begins_with",   sys_abi__string__begins_with,    SYS__STRING__BEGINS_WITH) \
    X(PKG, 113, "sys__float__of_number",      sys_abi__float__of_number,       SYS__FLOAT__OF_NUMBER) \
    X(PKG, 114, "sys__int__of_number",        sys_abi__int__of_number,         SYS__INT__OF_NUMBER) \
    X(PKG, 115, "sys__dictionary__has",       sys_abi__dictionary__has,        SYS__DICTIONARY__HAS) \
    X(PKG, 116, "sys__string__ends_with",     sys_abi__string__ends_with,      SYS__STRING__ENDS_WITH) \
    X(PKG, 117, "sys__dictionary__of_words",  sys_abi__dictionary__of_words,   SYS__DICTIONARY__OF_WORDS) \
    X(PKG, 118, "sys__node_array__length",    sys_abi__node_array__length,     SYS__NODE_ARRAY__LENGTH)

/* ── AND THE OPCODES, NAMED ──────────────────────────────────────────────────────────────────────────
 * ⚖ ARCHITECT: *"the enum addition on the opcodes."* A published verb had a number and no name, so every
 * caller — a composer, a test, a person reading a dispatch — had to carry the mapping itself. These are
 * the names, generated from the same rows the dispatch is, so a verb cannot be named one thing here and
 * dispatched as another.
 *
 * ⭐ THE VALUE IS THE PACKED ID AND NOT THE ROW'S BASE, because the packed id is what a program holds and
 * what the switch compares. A row carries a base; the package is applied HERE, once, at the gather —
 * which is the arrangement the tree already uses everywhere and the one that stopped 33 opcodes escaping
 * untagged when it was applied per-row instead.
 * ⛳ AND THEY ARE `constexpr uint64_t` RATHER THAN AN ENUM, because a second package's verbs carry its id
 * at bit 32 and would not fit the type a plain enum picks for small values.
 *
 * ⛳ EACH IS NAMED FOR THE COMPONENT THAT DEFINES IT AND FOR THE VERB IT IS — `SYS__<component>__<verb>`,
 * with nothing between them. Every other constant here is owned that way, from a fault word to a
 * geometry, so a reader who has the name knows which file to open; a flat prefix would name a space that
 * does not exist, since the ids are packed per package rather than dealt from one pool.
 * ⛔ AND NOTHING SAYS "VERB" IN IT, WHICH IS WORTH ONE LINE BECAUSE I PUT IT THERE. These are verbs
 * because they are named for what they DO — clone, type, create, get, set — and a word repeating that
 * classification carries no information a reader did not already have from reading the name.
 *
 * ⛳ THE NAMES THEMSELVES ARE GENERATED ONE FLOOR UP, in `language_contract_verbs.cuh` beside the roster,
 * from the rows every package writes. They cannot be generated here: a gather that reads EVERY package's
 * rows has to run after every package has written them, and this file is one package's.
 * ────────────────────────────────────────────────────────────────────────────────────────────────── */

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_MACROS_LANGUAGE_CONTRACT__VERBS_CUH */
