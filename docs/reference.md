# The reference — every verb a program can say

Written by `scripts/reference_document.py` from the comments in the source, and never by hand: a line here changes when the comment it comes from does, and the pre-push hook refuses a push where they differ. A verb is numbered by its package, its object and itself — `sys__dictionary__put` is in sys's dictionary — and a package's own words, those of no object, are its `.0`. A signature gives an argument's kind after a colon where its comment does (`row:int`), and what the verb answers after `->`. A word marked *(defun)* is written in Lisp in its package's `init.lisp`, over the verbs.

## 1 `sys` — the language, and the operating system it runs in

### 1.0 its own words

- **1.0.1** `(sys__add a:number b:number)` → `number` — a + b in a's kind: an INT takes only an INT, a FLOAT a FLOAT or an INT widened into it; anything else a TYPE error
- **1.0.2** `(sys__begin form:any …)` → `any` — the forms in order, and the last one's value
- **1.0.3** `(sys__defun env:env 'name:name 'parameters:form 'body:form)` → `truth` — define a procedure of the parameters and the body and bind it to the name in the specified environment — set where the environment holds the name, made where it does not
- **1.0.4** `(sys__eq a:any b:any)` → `truth` — check if two values have the same kind and the same word: a number's value, an object's reference — the same object, not two equal ones
- **1.0.5** `(sys__funcall …)` — *no comment says what it does*
- **1.0.6** `(sys__if test:truth 'then:form 'else:form)` → `any` — evaluate the test, then pick one arm or the other by its result (#t or #f): the chosen arm is left where the form stood to run next, the other never evaluated; any other test is refused
- **1.0.7** `(sys__less_than a:number b:number)` → `truth` — #t when a < b, in a's kind as sys__add; an INT compares signed
- **1.0.8** `(sys__let env:env 'name:name value:any … 'body:form)` → `any` — each name bound to its value for the body and unbound after it, and the body's value
- **1.0.9** `(sys__multiply a:number b:number)` → `number` — a × b in a's kind, as sys__add
- **1.0.10** `(sys__prog1 form:any …)` → `any` — evaluate the forms in order and return the first one's value, where begin returns the last — a call is laid down as one, so the body's value survives the unbinding after it
- **1.0.11** `(sys__subtract a:number b:number)` → `number` — a - b in a's kind, as sys__add
- **1.0.12** `(sys__unquote 'form:form)` → `any` — a copy of the form, left where the call stood to run next — an if with one arm and no test
- **1.0.13** `(sys__while 'test:form 'body:form)` → `truth` — the body run while the test is #t; #f when it ends, an error from the test or the body its answer instead

### 1.1 `list`

- **1.1.1** `(sys__list__clone x:list)` → `list` — create a deep copy of the list x as a new heap object, in this worker's own memory, answered as data; any other kind is refused
- **1.1.2** `(sys__list__position list:list value:any)` → `int` — where value first stands in list, counted from 0 as nth counts, by sys__eq's rule: the same kind and the same word, a name the list holds as written read as that name quoted
- **1.1.3** `(sys__list__shared_append list:list value:any)` → `truth` — append the value after the list's last one, locking the list while it does
- **1.1.4** `(sys__list__shared_length list:list)` → `int` — how many values the list holds, now
- **1.1.5** `(sys__list__shared_take list:list)` → `any` — remove the first value from the list and return it, its hold the program's — nil when the list is empty

### 1.2 `object`

- **1.2.1** `(sys__object__create kind:int arg:any …)` → `any` — create a new object of the specified kind from up to five arguments of the kind's own, answered as data
- **1.2.2** `(sys__object__type x:any)` → `int` — return the type of the object x refers to, as the number its kind's name is bound to; a number or a truth is refused (TYPE)

### 1.3 `system_register`

The system register: a row for each thing the whole machine has to reach and no scope may shadow — the workers, the symbol tables, the settings, the scheduler's queues.

- **1.3.1** `(sys__system_register__get element:int)` → `any` — read an element of the system register: the value arrives with its reference count already raised; nothing for an element that does not exist
- **1.3.2** `(sys__system_register__set element:int value:any)` → `truth` — set an element of the system register to the value: #t when it took the value, #f when it was refused, the fault channel saying why

### 1.4 `closure_bindings`

The closure bindings: what each name means, scope by scope, in the environment a form runs in.

- **1.4.1** `(sys__closure_bindings__add env:env 'name:name value:any …)` → `truth` — create a new binding in an environment, a scope of its own until sys__closure_bindings__remove leaves it
- **1.4.2** `(sys__closure_bindings__define env:env 'name:name value:any)` → `truth` — the name set where this environment holds it, entered here where it does not — what define lowers to
- **1.4.3** `(sys__closure_bindings__has env:env 'name:name)` → `truth` — whether the name is bound in the specified environment, in any of its scopes: a defun's procedure, a define's or a let's value
- **1.4.4** `(sys__closure_bindings__remove env:env 'name:name …)` → `truth` — remove the last assigned layer of bindings for the specified names; #t when every name had one to leave
- **1.4.5** `(sys__closure_bindings__set env:env 'name:name value:any)` → `truth` — change what a name already means in the specified environment — what set! lowers to; a name nobody bound is refused
- **1.4.6** `(sys__closure_bindings__viewonly env:env)` → `array` — generate a QUOTED_ARRAY of what the scopes mean, for a worker to be handed: its reads fall through to it, its writes stay its own

### 1.5 `int`

An int's arithmetic: both operands ints, the answer an int, wrapping at 64 bits.

- **1.5.1** `(sys__int__add a:int b:int)` → `int` — integer addition: both arguments INT, anything else a TYPE error — nothing is converted; the sum's low 64 bits
- **1.5.2** `(sys__int__less_than a:int b:int)` → `truth` — integer comparison: #t when a < b, compared signed; both arguments INT, anything else a TYPE error — nothing is converted
- **1.5.3** `(sys__int__multiply a:int b:int)` → `int` — integer multiplication: both arguments INT, anything else a TYPE error — nothing is converted; the product's low 64 bits — a table's row i of width is (sys__int__multiply i width) in
- **1.5.4** `(sys__int__of_number n)` → `int` — the number as an int: a real rounded toward zero (as Python's int(x)), an int itself
- **1.5.5** `(sys__int__quotient a:int b:int)` → `int` — a / b rounded toward zero, both read signed: both arguments INT, anything else a TYPE error; a b of 0 refused (OPCZ)
- **1.5.6** `(sys__int__remainder a:int b:int)` → `int` — what sys__int__quotient leaves, a - b · quotient, its sign a's: both arguments INT, anything else a TYPE error; a b of 0 refused (OPCZ)
- **1.5.7** `(sys__int__subtract a:int b:int)` → `int` — integer subtraction: both arguments INT, anything else a TYPE error — nothing is converted; it wraps at 64 bits — (sys__int__subtract 2 5) is the bits of -3, which a comparison that read them unsigned would call larger than every positive number; the int comparisons read them signed

### 1.6 `float`

A float's arithmetic: the first operand a float, the second a float or an int widened into it.

- **1.6.1** `(sys__float__add a:float b:number)` → `float` — float addition: a a FLOAT, b a FLOAT or an INT widened into it — an INT a, or anything else, a TYPE error
- **1.6.2** `(sys__float__less_than a:float b:number)` → `truth` — float comparison: #t when a < b; a a FLOAT, b a FLOAT or an INT widened into it — an INT a, or anything else, a TYPE error
- **1.6.3** `(sys__float__multiply a:float b:number)` → `float` — float multiplication: a a FLOAT, b a FLOAT or an INT widened into it — an INT a, or anything else, a TYPE error
- **1.6.4** `(sys__float__of_number n)` → `real` — the number as a real: an int converted (the nearest float64, as Python's float(n)), a real itself
- **1.6.5** `(sys__float__subtract a:float b:number)` → `float` — float subtraction: a a FLOAT, b a FLOAT or an INT widened into it — an INT a, or anything else, a TYPE error

### 1.7 `answer`

- **1.7.1** `(sys__answer__ready answer:answer)` → `truth` — #t once the value is there, #f while it is on its way: whether the computing is still waiting or the result is ready, not whether it went well
- **1.7.2** `(sys__answer__wait answer:answer)` → `any` — the computation's value, once the answer has it — the computation parked on its own worker until then

### 1.8 `package`

A package stood up: the call of its init in the list of inits the boot evaluates.

- **1.8.1** `(sys__package__has 'name:name)` → `truth` — whether this engine was built with the package the name spells: #t for one of its packages, #f for any other name; anything but a quoted name refused (TYPE)
- **1.8.2** `(sys__package__init 'inits:form)` → `truth` — the language's own package stood up — its call in the list of inits the boot evaluates

### 1.9 `dictionary`

A dictionary: values under keys — the settings, the symbol tables and the bindings are built on it.

- **1.9.1** `(sys__dictionary__get dict:dictionary key:any)` → `any` — the key's value, or nothing when the key is not there
- **1.9.2** `(sys__dictionary__has dict:dictionary key:any)` → `truth` — #t where the key holds a value (a value other than nothing): a program asks before it reads a config's optional key, as Python's .get(key, default) does
- **1.9.3** `(sys__dictionary__of_words text)` → `dictionary` — a text of names and numbers joined by underscores read into a sealed dictionary of ints: gemv_exact_7200_cache_room_1073741824 the name gemv_exact 7200 and cache_room 1073741824 — an autotune's file, which a program writes with sys__string__concatenate and reads back with sys__file__read_text (M5)
- **1.9.4** `(sys__dictionary__put dict:dictionary key:any value:any)` → `truth` — insert the key value pair in the specified dictionary: #t when it went in, #f on a sealed dictionary or a heap with no room, each raising its own fault
- **1.9.5** `(sys__dictionary__remove dict:dictionary key:any)` → `truth` — the key taken out: #t when it held a value, #f when it held none or the dictionary is sealed (which raises)

### 1.10 `node_array`

A node array: values in a row, read and written by position — a table of planes, a card's answers.

- **1.10.1** `(sys__node_array__get array:array i:int)` → `any` — element i, by value, a hold taken for the program
- **1.10.2** `(sys__node_array__length array:array)` → `int` — how many elements the array holds: a JSON array's, a list of matrices a program made
- **1.10.3** `(sys__node_array__of value…)` → `array` — a node array holding its arguments' values in order, one to twelve of them: the language's list word
- **1.10.4** `(sys__node_array__of_list 'values:form)` → `array` — a node array holding the values of the quoted list's elements in order, each evaluated where the call stands, any number of them: a table longer than a verb's twelve operands made in one call
- **1.10.5** `(sys__node_array__set array:array i:int value:any)` → `any` — value stored as element i, the array taking its own hold and letting go of what was there; value answered

### 1.11 `file`

A file, read-only, as a handle: what a verb reads an expert's bytes from.

- **1.11.1** `(sys__file__close handle:int)` → `nothing` — the handle closed; a number no open answered, or one closed already, refused (OPCT)
- **1.11.2** `(sys__file__map handle:int offset:int bytes:int)` → `region` — bytes of the file sys__file__open answered handle for, from offset, as a region of class file: copy-on-write, so a write lands in this process's copy of the page and never in the file
- **1.11.3** `(sys__file__open 'path:name [through_cache:truth])` → `int` — a read-only handle on the file, never zero; the worker's family opens it and later reads from it — only under a folder the boot named (the model folder, the experts' folders, a workspace where the boot has one), the path resolved first, every .. and link followed
- **1.11.4** `(sys__file__read handle:int offset:int bytes:int destination:region)` → `int` — bytes of the file from offset into the region from its first byte; the bytes read
- **1.11.5** `(sys__file__read_rows handle:int offset:int row_bytes:int rows:int stride:int destination:region)` → `int` — rows rows of row_bytes, the first at offset and each stride past the one before, into the region one after another: a tensor's column cut, an expert's part; the bytes read
- **1.11.6** `(sys__file__read_text handle:int)` → `string` — the whole file as a string: a model's config.json, for sys__json__parse (NN-327)
- **1.11.7** `(sys__file__size handle:int)` → `int` — the file's bytes
- **1.11.8** `(sys__file__write 'path:name text:string)` → `int` — the text's bytes as the file at the path, made where there is none and emptied where there is; the bytes written — only under a folder the boot named (the model folder; a workspace where the boot has one), the path resolved first, every .. and link followed

### 1.12 `worker`

WHICH WORKER THIS IS — : a computing unit, its computing base and the evaluator that uses both.

- **1.12.1** `(sys__worker__id)` → `int` — the worker this computation runs on, its index in the computing base
- **1.12.2** `(sys__worker__wait_idle worker:int)` → `truth` — #t once the worker is idle: its base free, its queue empty, nothing parked there

### 1.13 `pinned_ram_pad`

A card's landing pad: pinned RAM between the card and the machine, in chunks, one way to the card and one back.

- **1.13.1** `(sys__pinned_ram_pad__close)` → `nothing` — the calling worker's card's pad given back, its copies reached, and the region it was over let go
- **1.13.2** `(sys__pinned_ram_pad__move card_to:region host_from:region host_to:region card_from:region [threads:int])` → `int` — a region-to-region copy through the calling worker's card's pad, both ways at once: host_from's bytes (the host's RAM, or a file's map) to the card's region card_to from its first byte, and the card's region card_from's bytes into the host's RAM host_to — each way 0 for none — by threads threads (1 when left out); …
- **1.13.3** `(sys__pinned_ram_pad__open region:region up:int down:int)` → `int` — the calling worker's card's landing pad over region, a region of the registered class on that card ((sys__memory__reserve sys__memory__class__registered card bytes 0)): up chunks for what goes to the card and down for what comes back, the region's bytes shared among them in whole pages; the pad holds the region until …

### 1.14 `garbage_collection`

The garbage collection: an object torn down when its last hold goes — or, in the manual mode, held until the thread collects.

- **1.14.1** `(sys__garbage_collection__collect)` → `truth` — trigger a garbage collection of everything waiting on this thread's garbage disposal worklist — in the manual mode (sys__garbage_collection__manual #t) it is done this way, where the automatic mode deletes the garbage as it comes; #t in both
- **1.14.2** `(sys__garbage_collection__manual on:truth)` → `truth` — the manual mode on — this thread's teardowns wait — or off, which collects what waits; the mode it replaced

### 1.15 `scheduler`

The scheduler: computations queued on workers, each into an answer, and a computation going on as its next step on another worker.

- **1.15.1** `(sys__scheduler__add worker:int names:array actions:form [answer:answer])` → `answer` — queue a computation on another worker while this one carries on, its value going into the answer — answer, or a new one when it is left out — read with sys__answer__ready and sys__answer__wait
- **1.15.2** `(sys__scheduler__compute_inline 'form:form)` → `any` — the form run with this computation never given up at a slice, and its value
- **1.15.3** `(sys__scheduler__continue worker:int names:array program:array [waits:form])` → `truth` — end this step and go on as program, a closure form, on the worker, reading names as its closure starter bindings: its value fills the same answer this computation was asked for, so the caller never knows the work moved; with waits it is parked on that worker until every answer those names hold is filled, and reads …
- **1.15.4** `(sys__scheduler__continue_on worker:int)` → `truth` — move this computation to the worker — its environment and its program as it stands — to go on there from the next form, into the same answer
- **1.15.5** `(sys__scheduler__kill pid:int)` → `int` — the process killed: its requests taken off the queues, each answer filled with SCKL, and its steps ended at their next move; how many requests it took
- **1.15.6** `(sys__scheduler__pid)` → `int` — the process this computation is of — its request's, inherited by everything it asks — or 0 where no request runs
- **1.15.7** `(sys__scheduler__preemptive)` → `truth` — whether a spent slice may give this computation's worker up: #f inside sys__scheduler__compute_inline
- **1.15.8** `(sys__scheduler__stop pid:int)` → `truth` — the process asked to stop at the token it is on, read by its program with sys__scheduler__stopped; its requests run on
- **1.15.9** `(sys__scheduler__stopped)` → `truth` — #t once this computation's process has been asked to stop, or killed

### 1.16 `verb`

A verb: a word of the engine's own, compiled into one of its packages — what a program calls by name.

- **1.16.1** `(sys__verb__has 'name:name)` → `truth` — whether this engine has a verb of the name, in any of its packages: finer than sys__package__has, for an engine built with an older version of a package that lacks a newer verb

### 1.17 `string`

A string made from parts, and the name it spells — a generic's conversion named from two datatypes, then called with funcall.

- **1.17.1** `(sys__string__begins_with text prefix)` → `truth` — #t where the first text's bytes begin with the second's, a string or a quoted name each: a model's type read from its config against a family's ('qwen3_5 takes qwen3_5_text and qwen3_5_moe_text)
- **1.17.2** `(sys__string__concatenate a b …)` — a new string, the parts' texts one after another: a part a string, a quoted name or an int (its decimal digits)
- **1.17.3** `(sys__string__ends_with text suffix)` → `truth` — #t where the first text's bytes end with the second's, a string or a quoted name each: a record's name against a kind of record ('norm_weight takes every norm's gain)
- **1.17.4** `(sys__string__equal a b)` → `truth` — #t where the two texts are the same bytes, a string or a quoted name each: a record's name built from parts against the one a table holds
- **1.17.5** `(sys__string__less_than a b)` → `truth` — #t where the first text sorts before the second, byte by byte, a shorter one before a longer it begins: names put in order
- **1.17.6** `(sys__string__of_int n:int [width:int])` → `string` — the int's decimal digits as a string, a minus before a negative one, zeros before them up to width digits where a width is given (12 width 3 is "012"): a record's name or a file's built with sys__string__concatenate ("layers/" and a layer's number)
- **1.17.7** `(sys__string__to_name s)` — the name a string spells, as the composer writes that name where the verb runs: the same value as the name a program writes
- **1.17.8** `(sys__string__to_verb s)` → `any` — the verb or the binding the text names, to call with sys__funcall: a verb's name where a package has a verb of it — a verb wins, as at the head of a form — else the value the name is bound to here, a procedure a program defined or any other value

### 1.18 `error`

An error: what a computation answers where it went wrong, a value like any other, carrying its fault word — asked about without a raise.

- **1.18.1** `(sys__error__is value:any)` → `truth` — #t when the value is an error, #f for any other value — a number, a truth, a name, a reference of another kind — and it never raises
- **1.18.2** `(sys__error__refuse text:string [word:int])` → `error` — an error carrying a sentence the host prints with it: a load refused in the program's own words

### 1.19 `memory`

Memory outside the heap: a region reserved within the budget the start bound, carved, held in RAM, a file's span mapped as one — and what a program may ask of one.

- **1.19.1** `(sys__memory__available class:int worker:int)` → `int` — the bytes a reservation of the class on the worker can still take: the budget the start bound, less what is reserved: the host's RAM on a NUMA node, a card's memory on a card
- **1.19.2** `(sys__memory__bytes region:region)` → `int` — how many bytes the region spans
- **1.19.3** `(sys__memory__carve region:region bytes:int)` → `region` — the region's next bytes, a child holding its parent, so the parent's memory lasts as long as any child: a buffer's span, a vector's storage, a slot's
- **1.19.4** `(sys__memory__left region:region)` → `int` — the bytes a carve of the region can still take: the most one carve answers now, so a program asks before it carves rather than meeting MEFU
- **1.19.5** `(sys__memory__lock region:region)` → `region` — the region's pages held in RAM, never paged out, for as long as its memory lasts; answers the region
- **1.19.6** `(sys__memory__register region:region card:int)` → `region` — a region of the host's RAM registered with a card of the family this computation runs on: a new region of class registered, the card's view of the same bytes, holding the host region; a card's verb reads and writes it where the host region is refused it (NBOW)
- **1.19.7** `(sys__memory__reserve class:int worker:int bytes:int options:int)` → `region` — bytes of the class on the worker, committed now and charged to the budget
- **1.19.8** `(sys__memory__steps region:region)` → `truth` — whether the region's card marks steps: #t where a region of it, let go, waits for the card's step and its release waits for nothing; #f where the family marks none (its release of a card's region waits for the whole card) and for the host's memory (its release waits for nothing)
- **1.19.9** `(sys__memory__worker region:region)` → `int` — the worker the region belongs to: a NUMA node for the host's RAM, the card for a card's memory and a registered region

### 1.20 `path`

A path: a place on the machine's file system, named as a program names a file.

- **1.20.1** `(sys__path__exists 'path:name)` → `truth` — #t where the path names a file or a folder, #f where it names nothing

### 1.21 `clock`

A clock: the machine's monotonic time.

- **1.21.1** `(sys__clock__now_ns)` → `int` — a monotonic clock's reading in nanoseconds: two readings' difference is the time between them; the reading itself means nothing

### 1.22 `release_defer`

A card's verbs' deferred holds released once the card is past them (v4 part 3, M4.

- **1.22.1** `(sys__release_defer__release_queue)` → `int` — a card's verbs' deferred holds: the worker's pending list released once its card has reached its step (the thread yields while it waits; the card is never stopped), then its current list cut into the pending slot under a newly marked step; answers how many references the cut took

### 1.23 `json`

A JSON text read into the language's values: a model's config, its objects dictionaries.

- **1.23.1** `(sys__json__parse text:string)` → `any` — a JSON text read into the language's values: an object a sealed dictionary keyed by the names its keys spell, an array a node array, a string a string, a number an int or a real, true and false #t and #f, null nothing

## 2 `nn` — the Neural Network library

### 2.1 `package`

Standing this package up.

- **2.1.1** `(nn__package__init …)` — *no comment says what it does*

### 2.2 `buffer`

- **2.2.1** `(nn__buffer__copy from to bytes [1])` → `to` — bytes of from, wherever its bytes are, into to, one of this verb's own worker
- **2.2.2** `(nn__buffer__create_block class region bytes:int count:int)` → `class` — a buffer class's block made over a region (one block a class; a class is a number indexing nn's tables, not an object): count buffers of bytes laid in it from its first byte, the class's free list filled with them; class one of nn's (nn__buffer__class__resid … nn__buffer__class__table), a card class over the worker's …
- **2.2.3** `(nn__buffer__getnew size)` — the smallest class that fits, or an error
- **2.2.4** `(nn__buffer__getnew_ram size)` — the smallest RAM class that fits: bytes the card writes and the program reads where they are
- **2.2.5** `(nn__buffer__read_file destination handle:int offset:int)` → `destination` — the file's bytes from offset into the destination, as many as it holds: a buffer, a vector, a view of either, or a region — on a card straight from the file where its family can (the family's sys__file__read), after the card's queue is done with what was there

### 2.3 `kv`

cache[layer][token], SPELLED WHERE A PROGRAM READS IT.

- **2.3.1** `(nn__kv__reference layer token plane)` — MARKED FOR RETIREMENT (→ a view of the KV cache's element cache type): three integers in, a nn__kv_ref out

### 2.4 `swiglu`

THE FIRST ARITHMETIC THIS LANGUAGE HAS EVER PUBLISHED: swiglu's combine, over gate, up and out — three vectors of one length, answering the out vector so a program can chain it.

- **2.4.1** `(nn__swiglu__combine gate up out)` — MARKED FOR RETIREMENT (→ nn__vector__silu_multiply): out[i] = silu(gate[i]) * up[i] over three fp16 vectors of one length, answering OUT

### 2.5 `vector`

THE VECTOR — one position's values, all its heads, its length and its datatype recorded: a verb that answers one is the vector's.

- **2.5.1** `(nn__vector__add first second out)` — out[i] = first[i] + second[i], answering out so a program can chain it: the typed operator the three vectors' datatype names, fp16's or fp32's; out may be either
- **2.5.2** `(nn__vector__add_float first second out)` — two vectors of one length, each fp16 or fp32, added into out, fp16 or fp32: each element read as the float it is, the two added in float, the sum written once in out's datatype
- **2.5.3** `(nn__vector__add_fp32_fp32_fp32 first second out)` — two fp32 vectors summed into an fp32 vector of their length, which may be either: what a program adds to an attention's scores between nn__vector__attention_score and their softmax
- **2.5.4** `(nn__vector__angle_rows out frequencies:array first:int count:int scale:float position_scale:float)` → `out` — the rotary's table, rows first .. first + count of it: row p the cosines of p · f for each frequency f of the node array, then their sines, each times scale and then times position_scale, worked out in double precision and rounded once to fp32 — the bytes numpy makes of (concatenate([cos(p·f), sin(p·f)]) · scale · …
- **2.5.5** `(nn__vector__attention_absorb query weights out heads nope latent stride scale)` — each head's nope query halves absorbed into the latent: out[h] = scale · W_hᵀ q_h, latent halves a head
- **2.5.6** `(nn__vector__attention_decode query keys values scores out query_heads key_value_heads head_dimension from to)` — RETIRED ONCE COMPOSABLE (→ its scores with their softmax, then its mix, the macro composing them): one query's attention over positions from up to but not including to of a cache
- **2.5.7** `(nn__vector__attention_expand answer weights out heads width latent stride offset)` — each head's latent answer expanded by its width value rows, those from row offset of its stride: out[h] = W_h,v · o_h, width halves a head
- **2.5.8** `(nn__vector__attention_finish residual out query_heads head_dimension)` — the attention a residual stands for, as halves
- **2.5.9** `(nn__vector__attention_gate attended queries_and_gates out heads head_dimension)` — gated attention's output gate over every head: out = attended · σ(gate), a head's gate the halves after its query in queries_and_gates (a head's query, then its gate), the sigmoid rounded to a half before the multiply — nn__vector__sigmoid a head at a time, then nn__vector__pointwise_multiply, in one launch
- **2.5.10** `(nn__vector__attention_hyper_connection_collapse_fp32 streams mix out hidden stream_count)` — the streams (floats) collapsed into out (floats) by the pre weights mix already holds (its first stream_count floats): DeepSeek-V4's sites, each collapsing by the weights its previous site computed
- **2.5.11** `(nn__vector__attention_hyper_connection_post streams sublayer_output mix out hidden stream_count)` — stream j becomes post_j · sublayer_output + Σ_i comb_ij · stream_i, into out, which may be streams
- **2.5.12** `(nn__vector__attention_hyper_connection_post_fp32 streams sublayer_output mix out hidden stream_count)` — the same, the streams and out floats, sublayer_output halves
- **2.5.13** `(nn__vector__attention_hyper_connection_pre streams map biases scales out mix hidden stream_count iterations norm_epsilon epsilon)` — RETIRED ONCE COMPOSABLE (→ its logits, then pre, the macro composing them): the sublayer's input into out (hidden halves), and pre, post and comb into mix for nn__vector__attention_hyper_connection_post — twice (2 + stream_count)·stream_count floats, the map's logits passing through its second half between the door's …
- **2.5.14** `(nn__vector__attention_hyper_connection_pre_fp32 streams map biases scales out mix hidden stream_count iterations norm_epsilon epsilon)` — RETIRED ONCE COMPOSABLE (→ its logits, then pre, the macro composing them): the same, the streams floats and the sublayer's input into out as floats (hidden of them): a sink token's collapse is as large as its streams until it is normed (nn__vector__rmsnorm_fp32_fp16_fp16)
- **2.5.15** `(nn__vector__attention_index_pool keys gates places out pools dimension count)` — pools groups of count positions pooled into one row each: channel c of a pool the softmax over its positions of gates plus places, weighing their keys — keys and gates a row of dimension halves a position, places a row a place in the group, out a row a pool
- **2.5.16** `(nn__vector__attention_kimi_delta_step state convolved forget_beta dt_bias a_log gate norm_weight out heads head_dimension forget_lower_bound epsilon)` — one step of Kimi Delta Attention, every head: convolved is q · k · v after their conv, forget_beta the forget gate's projection (heads·head_dim) then the β logits (heads) — the two gemvs' outputs side by side, which keeps the verb inside the bridge's twelve arguments — dt_bias and a_log the gate's parameters, gate …
- **2.5.17** `(nn__vector__attention_merge first second into query_heads head_dimension)` — two residuals as one, into into, which may be first or second; answers into, so merges chain
- **2.5.18** `(nn__vector__attention_mix scores values out query_heads key_value_heads head_dimension from to)` — the values of positions from up to but not including to weighed by each query head's row of scores, into out, query_heads · head_dimension halves: the second half of nn__vector__attention_decode
- **2.5.19** `(nn__vector__attention_residual query keys values scores residual query_heads key_value_heads head_dimension from to)` — RETIRED ONCE COMPOSABLE (→ its weights, then the residual's mix, the macro composing them): the residual of one query over positions from up to but not including to, into residual
- **2.5.20** `(nn__vector__attention_residual_tq query key_codes key_scales value_codes value_scales scores residual query_heads key_value_heads head_dimension bits count)` — RETIRED ONCE COMPOSABLE (→ its weights, then the residual's mix, the macro composing them): the residual of one query over count positions of a TurboQuant tier of the cache: key and value rows t · key_value_heads + g, each head_dimension wide at bits a weight, both rotated as query is
- **2.5.21** `(nn__vector__attention_score query keys scores query_heads key_value_heads head_dimension from to)` — one query's scores over positions from up to but not including to of a cache, as they are before a softmax: query·key / √head_dimension, a row of to − from floats a query head
- **2.5.22** `(nn__vector__attention_softmax_sink scores sink rows length)` — each of rows rows of length scores (fp32) made weights, its sum taking one more term exp(sink[r]) (sink rows halves): DeepSeek-V4's attention sink
- **2.5.23** `(nn__vector__attention_states queries states current out how_many width rows with_current epsilon)` — a few queries' mix over a few states, each as wide as the model, in one launch: query h's scores over rows states of width halves and — with_current 1 — current normed with no weight; the scores over √width, their softmax, the states weighed by it into out, a row a query
- **2.5.24** `(nn__vector__clamp_silu_multiply gate_up:vector limit:float out:vector)` — RETIRED ONCE COMPOSABLE (→ clamp, silu, then pointwise_multiply, the macro composing them): GLM's activation, named as the chain of its operations: silu(min(gate, limit)) · clamp(up, −limit, limit), gate_up the gates then the ups, each as long as out; answers out
- **2.5.25** `(nn__vector__convert vector out)` — the vector into out, a vector of its length, in out's datatype: the conversion the pair of datatypes names, as for a matrix — and fp16 into fp32, each element exactly; a vector into its own datatype copied
- **2.5.26** `(nn__vector__convert_fp16_fp32 vector out)` — an fp16 vector into an fp32 vector of its length, each element exactly — a vector into a residual kept as floats (DeepSeek-V4's streams
- **2.5.27** `(nn__vector__convert_fp16_tqfp16 vector out)` — an fp16 vector turned into the pack's rotated basis, out tqfp16
- **2.5.28** `(nn__vector__convert_tq1_tqfp16 vector out)` — a TurboQuant vector at 1 bit a weight decoded into out, tqfp16
- **2.5.29** `(nn__vector__convert_tq2_tqfp16 vector out)` — a TurboQuant vector at 2 bits a weight decoded into out, tqfp16
- **2.5.30** `(nn__vector__convert_tq3_tqfp16 vector out)` — a TurboQuant vector at 3 bits a weight decoded into out, tqfp16
- **2.5.31** `(nn__vector__convert_tq4_tqfp16 vector out)` — a TurboQuant vector at 4 bits a weight decoded into out, tqfp16
- **2.5.32** `(nn__vector__convert_tq5_tqfp16 vector out)` — a TurboQuant vector at 5 bits a weight decoded into out, tqfp16
- **2.5.33** `(nn__vector__convert_tq8_tqfp16 vector out)` — a TurboQuant vector at 8 bits a weight decoded into out, tqfp16
- **2.5.34** `(nn__vector__convert_tqfp16_fp16 vector out)` — a tqfp16 vector turned back out of the pack's basis, out fp16
- **2.5.35** `(nn__vector__convert_tqfp16_tq4 vector out)` — a tqfp16 vector into a TurboQuant vector at 4 bits a weight: its codes and its scale — a rotated KV cache element
- **2.5.36** `(nn__vector__convert_tqfp16_tq8 vector out)` — a tqfp16 vector into a TurboQuant vector at 8 bits a weight: its codes and its scale — a rotated KV cache element
- **2.5.37** `(nn__vector__copy source out)` — the source's elements into out, answering it, bit for bit — a float's two halves as they lie — so a state of floats is kept and given back whole; a part of a vector is copied through its view
- **2.5.38** `(nn__vector__copy_matrix_row matrix row out)` — the matrix's row row into out, a vector of its columns, in out's datatype: the same datatype copied (a TurboQuant row its codes and its scale, into a TurboQuant vector of its width), a TurboQuant row into tqfp16 is decoded, and into fp16 decoded and turned back out of the pack's basis
- **2.5.39** `(nn__vector__create_turboquant codes scale length datatype)` — a TurboQuant vector: length weights of datatype in codes, its one fp16 scale in scale — the planes where they lie, a rotated KV cache row as its tier keeps it
- **2.5.40** `(nn__vector__datatype vector)` — the vector's datatype as a name, the one a program writes after nn__vector__datatype__: 'fp16, 'fp32, 'byte, 'turboquant_4bit … A buffer nobody typed is no vector, and is refused (NPDT)
- **2.5.41** `(nn__vector__delta_update_readout_rmsnorm_gate state query_key_value gate beta log_decay norm_weight out gate_function)` — every value head's recurrence at one token, its operations in their order: the query and the key l2-normalized; the delta (value − e^g · stateᵀ·key) · beta; the state decayed and the key's outer product with the delta added; the readout stateᵀ·query; rmsnorm'd, times norm_weight, times the gate function of gate
- **2.5.42** `(nn__vector__deltanet_readout state query out key_dimension value_dimension)` *(defun)* — DeltaNet's readout: the state, key_dimension rows of value_dimension floats, read by a query or a key into out — out[j] = Σ_i state[i][j] · query[i]
- **2.5.43** `(nn__vector__deltanet_step state convolved gate beta log_decay norm_weight out key_heads value_heads head_dimension gate_function)` *(defun)* — DeltaNet's step at one token, every head in one launch: the state, value_heads squares of head_dimension floats; the convolution's output, the queries then the keys (key_heads each) then the values; the gate's projection, the write strengths and the log decays, the gated norm's weight, out; and the gate function, …
- **2.5.44** `(nn__vector__elements_at vector positions)` — a LIST of floats, one per position, IN THE POSITIONS' OWN ORDER
- **2.5.45** `(nn__vector__engram_gate_fp32 streams key_value weights hidden stream_count epsilon)` — DeepSeek-V4's n-gram memory's write: each of the stream_count streams (floats) takes the value (key_value's last hidden halves) gated by how well it matches its key (key_value's first stream_count · hidden), weights the gate's maps' product a row a stream
- **2.5.46** `(nn__vector__exp values out)` — out[i] = exp(values[i]); nn__vector__exp_fp16_fp16 its typed operator, fp16 in and out
- **2.5.47** `(nn__vector__exp_fp16_fp16 values out)` — an fp16 vector's exponentials into an fp16 vector of its length
- **2.5.48** `(nn__vector__fill vector value:float)` → `vector` — every element of an fp16 or fp32 vector the value, rounded to it once: a constant a model's program reads (a gain of one, an offset)
- **2.5.49** `(nn__vector__fill_random vector seed:int low:float high:float)` → `vector` — every element of an fp16 or fp32 vector a number drawn evenly from [low, high) by a generator seeded with seed (splitmix64): the same seed the same elements on every machine and family — an autotune's probe data
- **2.5.50** `(nn__vector__gate_tanh first second forget gain out)` — RETIRED ONCE COMPOSABLE (→ tanh, pointwise_multiply and add, the macro composing them): a gate between two vectors, each side its own tanh: out[i] = (1 − tanh(forget[i]))·first[i] + tanh(gain[i])·second[i], five fp16 vectors of one length
- **2.5.51** `(nn__vector__getnew length datatype)` — a vector: length elements of datatype (nn__vector__datatype__fp16, __fp32 or __byte), a buffer of the smallest class that holds them, which records both; or an error, as getnew's
- **2.5.52** `(nn__vector__getnew_like vector datatype)` — a vector of the vector's length in datatype (nn__vector__datatype__tqfp16 …)
- **2.5.53** `(nn__vector__getnew_ram length datatype)` — the same from the RAM classes
- **2.5.54** `(nn__vector__l2_normalize values out)` — out[i] = values[i] · rsqrt(Σ_j values[j]² + 1e-6): a SUM, not a mean — rmsnorm divides by the length and this does not, a factor of 11.3 on a 128-wide head
- **2.5.55** `(nn__vector__l2_normalize_fp16_fp16 values out)` — an fp16 vector normalized into an fp16 vector of its length
- **2.5.56** `(nn__vector__length vector)` — how many elements the vector holds, as an int: a typed vector's, or a TurboQuant vector's weights
- **2.5.57** `(nn__vector__matrix_multiply_vector weights in out)` *(defun)* — the weights times a vector, into out: the typed operator the weights' datatype names, called by its name — an input it does not take converted first, and the product converted into out's datatype, fp16 or tqfp16
- **2.5.58** `(nn__vector__matrix_multiply_vector_fp16_fp16_fp16 weights in out)` — an fp16 matrix times an fp16 vector, into out, fp16
- **2.5.59** `(nn__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 1 bit a weight times a tqfp16 vector in integers (the input and the levels in int8), into out, fp16
- **2.5.60** `(nn__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 2 bits a weight times a tqfp16 vector in integers (the input and the levels in int8), into out, fp16
- **2.5.61** `(nn__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 3 bits a weight times a tqfp16 vector in integers (the input and the levels in int8), into out, fp16
- **2.5.62** `(nn__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 4 bits a weight times a tqfp16 vector in integers (the input and the levels in int8), into out, fp16
- **2.5.63** `(nn__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 5 bits a weight times a tqfp16 vector in integers (the input and the levels in int8), into out, fp16
- **2.5.64** `(nn__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 8 bits a weight times a tqfp16 vector in integers (the input and the levels in int8), into out, fp16
- **2.5.65** `(nn__vector__matrix_multiply_vector_tq1_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 1 bit a weight times a tqfp16 vector, into out, fp16
- **2.5.66** `(nn__vector__matrix_multiply_vector_tq2_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 2 bits a weight times a tqfp16 vector, into out, fp16
- **2.5.67** `(nn__vector__matrix_multiply_vector_tq3_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 3 bits a weight times a tqfp16 vector, into out, fp16
- **2.5.68** `(nn__vector__matrix_multiply_vector_tq4_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 4 bits a weight times a tqfp16 vector, into out, fp16
- **2.5.69** `(nn__vector__matrix_multiply_vector_tq5_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 5 bits a weight times a tqfp16 vector, into out, fp16
- **2.5.70** `(nn__vector__matrix_multiply_vector_tq8_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 8 bits a weight times a tqfp16 vector, into out, fp16
- **2.5.71** `(nn__vector__matrix_row matrix row)` — the matrix's row row as a vector of its datatype: an fp16 or fp32 row a typed view of the values, a TurboQuant row a TurboQuant vector over views of its codes and its own scale
- **2.5.72** `(nn__vector__matrix_transpose_multiply_vector weights in out)` — out[c] = Σ_r W[r][c]·x[r], its input and out fp16
- **2.5.73** `(nn__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16 weights in out)` — an fp16 matrix's transpose times an fp16 vector, into out, fp16: out[c] = Σ_r weights[r][c]·in[r]
- **2.5.74** `(nn__vector__mlp h1 table out [residual [group]])` → `out` — out = residual + down(swiglu(gate, up)(rmsnorm(h1))), the residual h1 when none is named
- **2.5.75** `(nn__vector__multimax values knees out)` — each value bent at four knees: y + t0·relu(r0 − y) + t1·relu(y − r1) + t2·relu(r2 − y)² + t3·relu(y − r3)², knees the four knees r then the four slopes t, halves; values and out fp16 vectors of one length, which may be one vector
- **2.5.76** `(nn__vector__partials_reduce group part out n [residual])` → `out ───────────────────────────────────────────────────` — *no comment says what it does*
- **2.5.77** `(nn__vector__penalize logits seen penalty)` — the repetition penalty over an fp16 vector of logits, in place: each token among seen, a node array of integers, has its logit divided by penalty when positive and multiplied by it otherwise, once however often it appears; an entry below zero — a place the ring has not filled — is skipped
- **2.5.78** `(nn__vector__pointwise_multiply first second out)` — out[i] = first[i] · second[i], the elementwise product: a multiplication of two vectors is elementwise, a dot product or an outer product, and the name says which
- **2.5.79** `(nn__vector__pointwise_multiply_fp16_fp16_fp16 first second out)` — two fp16 vectors' elementwise product into an fp16 vector of their length
- **2.5.80** `(nn__vector__quotient values divisor out)` — each element of an int32 vector divided, rounded toward zero as sys__int__quotient rounds: divisor an int32 vector of its length, an element each, or an int, every element's; out int32 of its length, which may be values
- **2.5.81** `(nn__vector__remainder values divisor out)` — what nn__vector__quotient leaves an element, its sign the element's, as sys__int__remainder: the operands and the refusals nn__vector__quotient's
- **2.5.82** `(nn__vector__rmsnorm values weight epsilon out)` — out[i] = values[i] * rsqrt(mean(values^2) + epsilon) * weight[i], the typed operator the values' datatype names: fp16 or fp32 values, the weight and out fp16 of their length
- **2.5.83** `(nn__vector__rmsnorm_fp16_fp16_fp16 values weight epsilon out)` — an fp16 vector normed into an fp16 vector of its length
- **2.5.84** `(nn__vector__rmsnorm_fp32_fp16_fp16 values weight epsilon out)` — an fp32 vector normed into an fp16 vector of its length: a hyper-connection's collapse, as large as its streams until it is normed
- **2.5.85** `(nn__vector__rope_angles cs position theta head_dim)` — the cosines and sines of one position into cs, fp32: head_dim/2 cosines then head_dim/2 sines, which is what nn__vector__rope_apply reads
- **2.5.86** `(nn__vector__rope_apply values angles out heads head_dimension)` *(defun)* — RoPE: every head of values, heads of head_dimension halves, turned at the position whose angles — head_dimension floats, the cosines then the sines — nn__vector__rope_angles made, into out, which may be values
- **2.5.87** `(nn__vector__rope_interleaved values angles out heads head_stride rotated inverse)` *(defun)* — RoPE on adjacent pairs: the first rotated halves of each of heads heads, a head head_stride halves on, values from head 0's first turned half; the angles rotated floats, the cosines then the sines; inverse 1 turns them back
- **2.5.88** `(nn__vector__rotate_adjacent_pairs values angles out head_stride rotated inverse)` — the first rotated halves of each head, a head head_stride halves on, turned on adjacent pairs — element 2i with 2i + 1 — by the angles: an fp32 vector of rotated, the cosines then the sines; inverse 1 turns them back
- **2.5.89** `(nn__vector__rotate_halves values angles out head_dimension)` — each head of head_dimension halves of an fp16 vector turned pairwise, its first half's element i with its second half's, by the angles: an fp32 vector of head_dimension, the cosines then the sines
- **2.5.90** `(nn__vector__rotate_halves_heads values angles out head_stride rotated)` — every head's first rotated halves of an fp16 vector turned pairwise, element i with element i + rotated/2, by the angles: an fp32 vector of rotated, the cosines then the sines; a head head_stride halves on, so the heads are the length's
- **2.5.91** `(nn__vector__scale values factor out)` — out[i] = values[i] · factor, the factor a float the program holds, so it crosses the door as a value and not as a buffer
- **2.5.92** `(nn__vector__scale_by_element values factors element out)` — out[i] = values[i] · factors[element]: the factor an element of an fp16 vector, so a loop over experts scales by each one's score with nothing copied; the element past the factors' length is refused (NPBN)
- **2.5.93** `(nn__vector__scale_by_element_fp16_fp16_fp16 values factors element out)` — an fp16 vector times an element of an fp16 vector, into an fp16 vector of its length
- **2.5.94** `(nn__vector__scale_fp16_fp16 values factor out)` — an fp16 vector times a float into an fp16 vector of its length
- **2.5.95** `(nn__vector__sigmoid values out)` — out[i] = 1 / (1 + exp(−values[i])), elementwise
- **2.5.96** `(nn__vector__sigmoid_fp16_fp16 values out)` — an fp16 vector's sigmoid into an fp16 vector of its length
- **2.5.97** `(nn__vector__signs_from_bits bits out [order:int])` → `out` — out's elements +1 or -1 from a plane of bits, a bit an element, the first element the first byte's highest bit (numpy's unpackbits) — or its lowest, with order 1 (bitorder="little", as a pack's __signs__ plane is read): a set bit -1, a clear one +1 — a rotation's signs from a pack's sign plane, exact in any datatype
- **2.5.98** `(nn__vector__silu_multiply gate:vector up:vector out:vector)` — RETIRED ONCE COMPOSABLE (→ silu, then pointwise_multiply, the macro composing them): out[i] = silu(gate[i]) · up[i], silu(x) = x / (1 + exp(−x)), over three fp16 vectors of one length: a SwiGLU MLP's activation, named as the chain of its operations; answers out
- **2.5.99** `(nn__vector__softcap_silu_multiply gate_up:vector gate_cap:float up_cap:float out:vector)` — RETIRED ONCE COMPOSABLE (→ scale, tanh, sigmoid, then pointwise_multiply, the macro composing them): Inkling 2's activation, named as the chain of its operations: gate_cap·tanh(gate / gate_cap) · σ(gate) · up_cap·tanh(up / up_cap), gate_up the gates then the ups, each as long as out; answers out
- **2.5.100** `(nn__vector__softmax values out)` — out[i] = exp(values[i] − max) / Σ_j exp(values[j] − max): a reduction, a second reduction, then a broadcast, three passes kept where a reader can follow why they are right
- **2.5.101** `(nn__vector__softmax_fp16_fp16 values out)` — an fp16 vector's softmax into an fp16 vector of its length
- **2.5.102** `(nn__vector__softplus values out)` — out[i] = log(1 + exp(values[i])), in the form that is total: max(x, 0) + log1p(exp(−|x|)), the exponent never positive
- **2.5.103** `(nn__vector__softplus_fp16_fp16 values out)` — an fp16 vector's softplus into an fp16 vector of its length
- **2.5.104** `(nn__vector__tanh values out)` — out[i] = tanh(values[i])
- **2.5.105** `(nn__vector__tanh_fp16_fp16 values out)` — an fp16 vector's tanh into an fp16 vector of its length
- **2.5.106** `(nn__vector__top_k values k picks weights)` — the k largest of an fp16 vector's values: their indices into the first k elements of picks, a node array the program made, and their softmax into the first k of weights, an fp16 vector; answers picks
- **2.5.107** `(nn__vector__top_k_biased logits k picks weights bias scale)` — GLM 5.3's and DeepSeek V3's router: the k experts whose σ(logit) + bias is largest into picks, their σ(logit) — without the bias — normalised to one and times scale into weights
- **2.5.108** `(nn__vector__top_k_scored logits k picks weights bias scale score)` — top_k_biased with the router's score a choice: score 0 the logit as it is, 1 its sigmoid, 2 √softplus (DeepSeek-V4's)
- **2.5.109** `(nn__vector__top_k_scored_pair logits k picks weights bias factor score)` — a router of two: logits an fp16 vector of two routers' logits over the same experts, one router's after the other's; an expert's score the sum of its two (score as top_k_scored names it: 0 the logit, 1 its sigmoid, 2 √softplus) plus its bias; the k highest into picks, a node array, their sums — without the bias — …
- **2.5.110** `(nn__vector__view vector start count [datatype])` — count ELEMENTS from element start, as an nn__weights: a vector of its source's datatype, or of datatype where its source is a buffer nobody typed
- **2.5.111** `(nn__vector__zero vector)` — every element of the vector set to zero, answering it: any element datatype, the one verb here with nothing to overflow, so it launches with no fault word

### 2.6 `result`

THE RESULT — a number a verb writes into a result buffer as one stamped word, read by nn__result__read: the largest element's index, a dot product, an element, a draw.

- **2.6.1** `(nn__result__argmax values out)` — the index of the largest element of an fp16 vector, as a 32-bit value in out, a result buffer; (nn__result__read out) reads it
- **2.6.2** `(nn__result__argmax_fp16 values out)` — the index of an fp16 vector's largest element, into a result buffer
- **2.6.3** `(nn__result__dot_product first second out)` — Σ first[i]·second[i] over two fp16 vectors of one length, summed in fp32, as a float in out, a result buffer (nn__result__read reads it)
- **2.6.4** `(nn__result__dot_product_fp16_fp16 first second out)` — two fp16 vectors' dot product, into a result buffer
- **2.6.5** `(nn__result__draw weights k top_p seed position out)` — one of k weights (halves, largest first, as nn__vector__top_k leaves them) drawn after the top-p cut, as an integer in out: its place in weights, which sys__node_array__get turns into the pick
- **2.6.6** `(nn__result__element_at vector index out)` — element index of an fp16 vector, as a float in out, a result buffer
- **2.6.7** `(nn__result__read b)` — the value the last value verb wrote into b, as an INT or a FLOAT

### 2.7 `turboquant`

THE MATRIX — nn's object for a two-dimensional tensor, its shape and its datatype recorded, and its verbs: its conversions, its products and its rows.

- **2.7.1** `(nn__turboquant__gemv codes scales x out rows cols d)` — MARKED FOR RETIREMENT (→ nn__vector__matrix_multiply_vector): out = W x, each weight decoded where it is used and never stored
- **2.7.2** `(nn__turboquant__gemv_n codes scales x out rows cols d n)` — MARKED FOR RETIREMENT (→ nn__matrix__matrix_multiply): nn__turboquant__gemv for n inputs (1 … 4), x's rows cols apart and out's rows apart, each answer the one-input verb's to the bit: the matrix read once for all of them (a draft's check, both positions through the head)

### 2.8 `element_cache`

THE LOAD PROTOCOL — THEY ARE VERBS AND NOT RAW DOORS because the page index lives in the device heap, so anything that walks it runs on the card — the choice was made for us rather than taken.

- **2.8.1** `(nn__element_cache__assign_address layer:int nn__element_cache__type:int element:int address:int)` → `nothing` — the address assigned to the key [layer][type][element]: a reserved slot, its bytes already written by the host, is recorded as holding that element, so a view of the key finds it, and the slot leaves the pending list
- **2.8.2** `(nn__element_cache__borrow nn__element_cache__type:int depth:int ends:node_array)` — answers int: runs of memory the KV cache has not reached, added to a type as slots, none in use yet: ends a node array of integers, each the end of a run of depth slots in this worker's arena; answers how many slots were borrowed
- **2.8.3** `(nn__element_cache__borrowed_in_use nn__element_cache__type:int [count:int] [tier:nn__expert_tier])` — answers int: how many of the type's borrowed slots are in use: given count, that many — more threaded into the free list, fewer first waiting for every copy in flight, evicting the elements of the slots handed back and taking them off the list, the card's tier told; with none, how many are in use now
- **2.8.4** `(nn__element_cache__counter name:name [rank:int])` — answers int: one of the element cache's counts, by its name: 'misses (reads a pick had to ask for itself), 'predicted (reads a prediction queued) and 'predicted_used (of those, the ones a pick then asked for), 'wait_ns and 'waits (the time a layer waited on its reads, and how many times), 'promoted (promotions …
- **2.8.5** `(nn__element_cache__create region mode:int slices:int collections:array)` → `cache` — a worker's cache of elements stood over region: its collections laid in it one after another, each collections' node array of (up_bytes down_bytes slots lendable anchored) — a slot's two halves, how many slots, how many it may be lent, 1 where it is never evicted — its free list threaded; mode …
- **2.8.6** `(nn__element_cache__create_row cache layer:int type:int count:int)` → `cache` — the row [layer][type] of the cache's table made, count empty places, once
- **2.8.7** `(nn__element_cache__layer_create layer:int nn__element_cache__type:int elements:int)` → `nothing` — makes a layer's row of the index for one type, elements wide: only the loader knows the width
- **2.8.8** `(nn__element_cache__matrix layer type element offset rows columns datatype)` *(defun)* — a matrix straight from a slot of the element cache — its values from offset, and a TurboQuant matrix's row scales right after them, as the loader's slot plan lays them; an fp16 matrix has no scales
- **2.8.9** `(nn__element_cache__pending)` → `int` — how many reserved slots are neither assigned nor revoked: 0 when every reservation was settled
- **2.8.10** `(nn__element_cache__prefetch layer:int nn__element_cache__type:int picks:node_array backing:node_array)` — answers int: the same as request, as a prediction: counted apart, and a pick asking for it later is what makes it one that came true
- **2.8.11** `(nn__element_cache__request layer:int nn__element_cache__type:int picks:node_array backing:node_array)` — answers int: the experts of picks (at most 16) asked for: a resident one touched, a missing one given a slot (never another of picks') and its read from where backing says the pack keeps it queued on the loader's threads; answers how many are on their way
- **2.8.12** `(nn__element_cache__reserve nn__element_cache__type:int)` → `int` — takes a free slot of that type for the host to fill: answers the slot's card address and lists it as pending; refused when the type has no free slot
- **2.8.13** `(nn__element_cache__revoke address:int)` → `nothing` — gives a reserved slot back to its type unfilled, off the pending list; an address never reserved refused
- **2.8.14** `(nn__element_cache__settle layer:int nn__element_cache__type:int)` — answers truth: #t when every read of the layer's band of that type has arrived and been assigned
- **2.8.15** `(nn__element_cache__slot cache layer:int type:int place:int)` → `view` — a slot of collection type taken from the cache and given to the place [layer][type][place] of a row nn__element_cache__create_row made, answering a view of the whole slot — what reserve and assign_address do in two calls and an address, in one and none (v4 part 3, M4)
- **2.8.16** `(nn__element_cache__type_value type)` *(defun)* — a cache element type's number, the one the element cache's verbs take, from the name a program writes
- **2.8.17** `(nn__element_cache__view layer:int nn__element_cache__type:int element:int offset:int bytes:int)` → `buffer` — a view of bytes bytes, offset bytes into the slot holding [layer][type][element]: one tensor of a slot (a weight's codes or its scales, a layer's keys) read where it lies, the element looked up in the index

### 2.9 `hadamard`

THE ROTATION — R(v) = H·(S⊙v), and it is the GAUSSIAN family's PRECONDITION rather than an optimisation beside it.

- **2.9.1** `(nn__hadamard__blocks x sign out n block inverse)` — MARKED FOR RETIREMENT (→ the fp16 ↔ tqfp16 conversions, a row at a time): the rotation in blocks of block (a power of two, at most 512), each on its own: a head at a time, for the KV cache
- **2.9.2** `(nn__hadamard__rotate x sign out n)` — MARKED FOR RETIREMENT (→ nn__vector__convert_fp16_tqfp16 and nn__matrix__convert_fp16_tqfp16): the sign vector need only be as wide as the widest block, and a length the block ladder cannot place is refused with the rotation's own word

### 2.10 `expert`

THE MATVEC AT FULL PRECISION — (… weights x out rows cols), every operand fp16, the accumulator fp32, answering the out buffer so a program can chain it.

- **2.10.1** `(nn__expert__multiply_fp16 W x out rows cols)` — MARKED FOR RETIREMENT (→ nn__vector__matrix_multiply_vector, an fp16 matrix): out = W x, W rows × cols as stored, every operand fp16 and the accumulator fp32

### 2.11 `matrix`

IT REFUSES TO WORK IN PLACE — a square matrix swaps pairs and a rectangular one needs a cycle walk, so allowing the square case would make the algorithm depend on numbers the call site does not show.

- **2.11.1** `(nn__matrix__attention_absorb query weights out heads nope latent stride scale rows)` — nn__vector__attention_absorb for rows rows in one launch: row t's queries heads · nope halves on, its absorbed latents heads · latent on
- **2.11.2** `(nn__matrix__attention_expand answer weights out heads width latent stride offset rows)` — nn__vector__attention_expand for rows rows in one launch: row t's latents heads · latent halves on, its expanded answers heads · width on
- **2.11.3** `(nn__matrix__attention_hyper_connection_post_fp32 streams sublayer_output mix out hidden stream_count rows)` — nn__vector__attention_hyper_connection_post_fp32 for rows rows in one launch: row t's streams and out stream_count · hidden floats on, its sublayer's output hidden halves on, its weights the record nn__matrix__attention_hyper_connection_pre_fp32 left in mix
- **2.11.4** `(nn__matrix__attention_hyper_connection_pre_fp32 streams map biases scales out mix hidden stream_count iterations norm_epsilon epsilon rows)` — nn__vector__attention_hyper_connection_pre_fp32 for rows rows in two launches: row t's streams stream_count · hidden floats on, its collapse hidden floats on in out, its weights a record of twice (2 + stream_count)·stream_count floats on in mix — what nn__matrix__attention_hyper_connection_post_fp32 reads
- **2.11.5** `(nn__matrix__attention_layer xs table first h1s rows)` → `h1s` — positions first .. first + rows, a row of xs each — the norm, the queries and keys in one grouped launch and the values straight into their cache rows, RoPE on the queries and on the keys into theirs, every key and value of the chunk written before any query reads them, row r attending the cache's rows 0 .. first + r …
- **2.11.6** `(nn__matrix__convert matrix out)` *(defun)* — the matrix into out, a matrix of its shape, in out's datatype: the conversion the pair of datatypes names, called by its name — fp16 and a TurboQuant width, which no one word joins, through tqfp16
- **2.11.7** `(nn__matrix__convert_fp16_fp16 matrix out)` — an fp16 matrix copied into out, an fp16 matrix of its shape
- **2.11.8** `(nn__matrix__convert_fp16_tqfp16 matrix out)` — an fp16 matrix's rows turned into the pack's rotated basis, out tqfp16 of its shape
- **2.11.9** `(nn__matrix__convert_fp32_fp32 matrix out)` — an fp32 matrix copied into out, an fp32 matrix of its shape
- **2.11.10** `(nn__matrix__convert_tq1_tq1 matrix out)` — a TurboQuant matrix at 1 bit a weight copied into out, its codes and its row scales as they are
- **2.11.11** `(nn__matrix__convert_tq1_tqfp16 matrix out)` — a TurboQuant matrix at 1 bit a weight decoded into out, tqfp16: its rows in the pack's rotated basis, as the codec left them
- **2.11.12** `(nn__matrix__convert_tq2_tq2 matrix out)` — a TurboQuant matrix at 2 bits a weight copied into out, its codes and its row scales as they are
- **2.11.13** `(nn__matrix__convert_tq2_tqfp16 matrix out)` — a TurboQuant matrix at 2 bits a weight decoded into out, tqfp16: its rows in the pack's rotated basis, as the codec left them
- **2.11.14** `(nn__matrix__convert_tq3_tq3 matrix out)` — a TurboQuant matrix at 3 bits a weight copied into out, its codes and its row scales as they are
- **2.11.15** `(nn__matrix__convert_tq3_tqfp16 matrix out)` — a TurboQuant matrix at 3 bits a weight decoded into out, tqfp16: its rows in the pack's rotated basis, as the codec left them
- **2.11.16** `(nn__matrix__convert_tq4_tq4 matrix out)` — a TurboQuant matrix at 4 bits a weight copied into out, its codes and its row scales as they are
- **2.11.17** `(nn__matrix__convert_tq4_tqfp16 matrix out)` — a TurboQuant matrix at 4 bits a weight decoded into out, tqfp16: its rows in the pack's rotated basis, as the codec left them
- **2.11.18** `(nn__matrix__convert_tq5_tq5 matrix out)` — a TurboQuant matrix at 5 bits a weight copied into out, its codes and its row scales as they are
- **2.11.19** `(nn__matrix__convert_tq5_tqfp16 matrix out)` — a TurboQuant matrix at 5 bits a weight decoded into out, tqfp16: its rows in the pack's rotated basis, as the codec left them
- **2.11.20** `(nn__matrix__convert_tq8_tq8 matrix out)` — a TurboQuant matrix at 8 bits a weight copied into out, its codes and its row scales as they are
- **2.11.21** `(nn__matrix__convert_tq8_tqfp16 matrix out)` — a TurboQuant matrix at 8 bits a weight decoded into out, tqfp16: its rows in the pack's rotated basis, as the codec left them
- **2.11.22** `(nn__matrix__convert_tqfp16_fp16 matrix out)` — a tqfp16 matrix's rows turned back out of the pack's basis, out fp16 of its shape
- **2.11.23** `(nn__matrix__convert_tqfp16_tq4 matrix out)` — tqfp16 rows into a TurboQuant matrix at 4 bits a weight: its codes and one scale a row
- **2.11.24** `(nn__matrix__convert_tqfp16_tq8 matrix out)` — tqfp16 rows into a TurboQuant matrix at 8 bits a weight: its codes and one scale a row
- **2.11.25** `(nn__matrix__convert_tqfp16_tqfp16 matrix out)` — a tqfp16 matrix copied into out, a tqfp16 matrix of its shape
- **2.11.26** `(nn__matrix__copy_rows in in_stride out out_stride width rows)` — rows rows of width halves, in_stride halves apart in in, written out_stride apart in out, in one launch: a part of each row of a wider record into rows of its own, or a chunk's rows into the rows of a wider record
- **2.11.27** `(nn__matrix__create_fp16 data rows columns)` — a matrix: rows × columns halves in data, row after row
- **2.11.28** `(nn__matrix__create_fp32 data rows columns)` — a matrix: rows × columns floats in data, row after row — a state of floats, a DeltaNet layer's, seen as the matrix it is with nothing copied
- **2.11.29** `(nn__matrix__create_tqfp16 data rows columns)` — a matrix: rows × columns halves in the pack's rotated basis in data, row after row — a tqfp16 vector's heads, seen as the rows they are, with nothing copied
- **2.11.30** `(nn__matrix__create_turboquant codes lut rows columns datatype)` — a matrix: rows × columns weights, TurboQuant codes of datatype (nn__matrix__datatype__tq4 …) in codes, one fp16 scale a row in lut
- **2.11.31** `(nn__matrix__data_bytes rows columns datatype)` — the bytes a matrix of that shape and datatype keeps its values in: a TurboQuant matrix's codes (its row scales after them are rows × 2 more), an fp16 or tqfp16 matrix's halves, an fp32 matrix's floats
- **2.11.32** `(nn__matrix__datatype matrix)` — the matrix's datatype as a name, the one a program writes after nn__matrix__datatype__: 'fp16, 'tq4, 'tqfp16 … — what a generic verb builds a conversion's name from
- **2.11.33** `(nn__matrix__decay_add_outer matrix log_decay left right)` — matrix ← e^log_decay · matrix + left · rightᵀ, in place: an fp32 matrix of left's length in rows and right's in columns, the two fp16 vectors; answers the matrix
- **2.11.34** `(nn__matrix__dimensions matrix)` — the matrix's rows and columns, a list of two ints: (rows columns)
- **2.11.35** `(nn__matrix__engram_lookup token back table out)` → `out` — ▶ contracts/objects/ngram.cuh
- **2.11.36** `(nn__matrix__from_vectors vectors out)` — a list of vectors, wherever each lies, copied in its order into the rows of out, a matrix of their datatype with a row for each and their length for its columns; answers out
- **2.11.37** `(nn__matrix__getnew rows columns datatype)` — a matrix of rows × columns of datatype — fp16, fp32 or a TurboQuant width — over one buffer from the smallest class that holds it: its values, then a TurboQuant matrix's one scale a row
- **2.11.38** `(nn__matrix__getnew_like matrix datatype)` — a matrix of the matrix's rows and columns in datatype (nn__matrix__datatype__tqfp16 …), its values and a TurboQuant matrix's scales in one buffer
- **2.11.39** `(nn__matrix__getnew_ram rows columns datatype)` — the same from the classes in RAM
- **2.11.40** `(nn__matrix__l2_clip matrix limit out)` — each row of an fp16 matrix held to the length limit: a row longer than it scaled down to it, a shorter one as it is (x · min(limit / (‖x‖ + 1e-6), 1)), into out, an fp16 matrix of its shape (it may be the matrix)
- **2.11.41** `(nn__matrix__matrix_multiply weights in out)` *(defun)* — the weights times a matrix of inputs, a row each, into out, a row a product: the typed operator the weights' datatype names, called by its name — inputs it does not take converted first, and the products converted into out's datatype, fp16 or tqfp16
- **2.11.42** `(nn__matrix__matrix_multiply_fp16_fp16_fp16 weights in out)` — an fp16 matrix times an fp16 matrix of inputs, into out, fp16, a row a product
- **2.11.43** `(nn__matrix__matrix_multiply_tq1_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 1 bit a weight times a tqfp16 matrix of inputs, into out, fp16, a row a product
- **2.11.44** `(nn__matrix__matrix_multiply_tq2_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 2 bits a weight times a tqfp16 matrix of inputs, into out, fp16, a row a product
- **2.11.45** `(nn__matrix__matrix_multiply_tq3_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 3 bits a weight times a tqfp16 matrix of inputs, into out, fp16, a row a product
- **2.11.46** `(nn__matrix__matrix_multiply_tq4_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 4 bits a weight times a tqfp16 matrix of inputs, into out, fp16, a row a product
- **2.11.47** `(nn__matrix__matrix_multiply_tq5_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 5 bits a weight times a tqfp16 matrix of inputs, into out, fp16, a row a product
- **2.11.48** `(nn__matrix__matrix_multiply_tq8_tqfp16_fp16 weights in out)` — a TurboQuant matrix at 8 bits a weight times a tqfp16 matrix of inputs, into out, fp16, a row a product
- **2.11.49** `(nn__matrix__mlp h1 table out rows [group])` → `out` — out = h1 + mlp(rmsnorm(h1)) for rows rows, each row's output where its input is
- **2.11.50** `(nn__matrix__multiply_transpose A B out)` — · *"yes as fp16 if we need to enlarge we will do once we hit some clipping point"*: out[i][j] = ⟨row i of A, row j of B⟩, row against row — A a TurboQuant matrix (its codes through their levels and its row scales, never decoded) or a tqfp16 one, and B tqfp16, the pack's basis both, which the dot product cancels; or …
- **2.11.51** `(nn__matrix__rmsnorm values weight epsilon out)` — nn__vector__rmsnorm over each row of a matrix, fp16 or fp32, every row by the same weight (halves, a row's columns at the least), into out, an fp16 matrix of its shape, which may be an fp16 values: a chunk's rows normed, or a position's heads each by its own size
- **2.11.52** `(nn__matrix__rotate_adjacent_pairs values angles out rows heads row_stride head_stride rotated inverse)` — nn__vector__rotate_adjacent_pairs for rows rows in one launch, each by its own angles: row r's first turned half row_stride halves on in values and out, its heads heads head_stride apart, its angles rotated floats on in angles (the cosines then the sines)
- **2.11.53** `(nn__matrix__row_reorder matrix order out)` — order an int32 vector a value a row of the matrix: that row's place in out, counted from 1, 0 a row not exported, each place named by one row at most
- **2.11.54** `(nn__matrix__row_replace matrix positions out)` — positions an int32 vector a value a row of the matrix: the row of out it is written into, counted from 1, 0 a row not written, each row of out named by one row at most; the row converted into out's datatype on the way
- **2.11.55** `(nn__matrix__softcap_silu_multiply gate_up gate_cap up_cap out)` — nn__vector__softcap_silu_multiply over each row of an fp16 matrix in one launch: a row of gate_up its gates then its ups, each as long as a row of out, an fp16 matrix of its rows
- **2.11.56** `(nn__matrix__top_k values k out picks_at weights_at row_bytes)` — nn__vector__top_k over each row of an fp16 matrix, into a buffer of rows row_bytes apart rather than a node array: each row's k largest, the largest first, as 8-byte words at byte picks_at of its row of out, their softmax as halves at byte weights_at — a chunk's router picks written into its hand rows, which a CPU …
- **2.11.57** `(nn__matrix__top_k_scored_pair logits k out picks_at weights_at row_bytes bias factor score)` — top_k_scored_pair over each row of an fp16 matrix of logits, into a buffer of rows row_bytes apart as nn__matrix__top_k writes them: a row's picks as 8-byte words at byte picks_at of its row of out, its weights as halves at byte weights_at — a chunk's hands
- **2.11.58** `(nn__matrix__transpose matrix out)` — an fp16 matrix of rows × columns into out, an fp16 matrix of columns × rows over another plane
- **2.11.59** `(nn__matrix__view matrix row_start rows column_start columns)` — rows row_start … and columns column_start … of a matrix, rows by columns, as a list of products reads them: the matrix's base, stride and height, and these (nothing copied)

### 2.12 `deltanet`

THE CAUSAL CONV AND ITS ROLLING WINDOW — Depthwise, 4 taps, 3 columns retained, silu fused in because the reference's own function takes the activation as an argument and the caller passes config.hidden_act.

- **2.12.1** `(nn__deltanet__conv_step w s x out ch)` — one step of the causal convolution: the window s shifts in x, and out is the tap-weighted sum
- **2.12.2** `(nn__deltanet__rank_1_update state key delta log_decay key_dimension value_dimension)` *(defun)* — DeltaNet's state update: the state, key_dimension rows of value_dimension floats, decayed by e^log_decay and given the outer product of the key and the delta

### 2.13 `expert_tier`

A card's tier of experts given its share of a prompt chunk: the rows' picks it takes marked held, for the CPUs to skip.

- **2.13.1** `(nn__expert_tier__note hands:buffer tier:nn__expert_tier layer:int rows:int row_bytes:int picks_at:int line:int)` — answers buffer: a card's tier given its share of a prompt chunk's picks, before the CPUs are handed theirs: rows rows of a model's hands, each row_bytes bytes, a row's picks top_k integers at byte picks_at of it, noted by the card whose tier tier holds for this worker; answers hands
- **2.13.2** `(nn__expert_tier__register address:int bytes:int)` — answers int: bytes: RAM this process holds, bytes from address, registered with the calling worker's family — a promotion whose runs lie in it copied by the card's copy engine straight from where it lies
- **2.13.3** `(nn__expert_tier__written tier:nn__expert_tier)` — answers nn__expert_tier: the CPUs done with a layer: said by the card's program once the CPUs have handed back a layer's experts: where promotions are held until then (SILVANN_HOLD_PROMOTIONS

### 2.14 `partials`

A TENSOR-PARALLEL GROUP'S PARTIAL SUMS — a worker joins a group as one of its ranks, and every rank's partial is added up a tree onto rank 0 and the sum sent back down it, over the cards' own memory.

- **2.14.1** `(nn__partials__join group rank ranks fan)` → `#t ───────────────────────────────────────────────────────────────` — *no comment says what it does*

### 2.15 `convolution`

THE CONVOLUTION — a short causal convolution's step, a launch; the two rows after it are a gate between two vectors and a few queries' mix over a few states as wide as the model, a launch each.

- **2.15.1** `(nn__convolution__step x history taps made out width count group scale)` — a short causal convolution's step, a channel its own taps: out[c] = scale · (x[c] + Σ tap[lag][c] · x_lag[c]) over this position's input and the count − 1 before it

### 2.16 `products`

A LIST OF PRODUCTS, BOUND WHEN THE PROGRAM LOADS — : a program's init makes a site's list once — its entries, their final steps — and a token runs it in one call.

- **2.16.1** `(nn__products__add list x matrix out)` — an entry: matrix, a TurboQuant matrix, times x, halves of its columns, into out, halves of its rows
- **2.16.2** `(nn__products__new contract)` — an empty list of products under contract (nn__products__exact, nn's order), to be filled by nn__products__add and nn__products__step and run by nn__products__run
- **2.16.3** `(nn__products__of contract entries)` — a list of products under contract — nn__products__exact, nn__products__fastfloat or nn__products__fastint8 — made once from entries: a node array (sys__node_array__of) of entries, each a node array (a b out), (a b out steps) or (a group out steps pairs): b a matrix times a, a vector of its columns, into out, a vector …
- **2.16.4** `(nn__products__run list)` — every entry of the list computed: a typed list (nn__products__of) by nn's nn__vector__products, a list made by new, add and step in one call of the products door; on the worker it was made for
- **2.16.5** `(nn__products__step list kind operand)` — a final step of the entry added last, after its steps so far: kind one of nn__products__step__round, __bias, __scale_feature, __scale_position, __softplus, __sigmoid; operand a vector of halves — a feature's for bias and scale_feature (the entry's rows at the least), one element for scale_position — or 0 where the …

### 2.17 `kv_cache`

THE KV CACHE THAT OWNS ITS LENGTH (v4 part 2, block 4; 2026-12-23: the cache owns its live length): a store of positions made at load, written a position at a time, its heads' views a list of products' operands, each read up to the length the cache holds.

- **2.17.1** `(nn__kv_cache__create keys values key_scales value_scales format capacity key_value_heads head_dimension ring)` — a cache over its planes, holding none of its positions yet: format nn__matrix__datatype__fp16, …__tq8 or …__tq4; keys and values capacity · key_value_heads rows each (halves, or a TurboQuant row's codes), and for TurboQuant key_scales and value_scales a half a row (0 for halves); ring 1 for a ring, 0 for a cache that …
- **2.17.2** `(nn__kv_cache__full cache)` — true when the cache holds as many positions as it can: a ring's next write takes the place of its oldest, and a cache that is no ring takes no more
- **2.17.3** `(nn__kv_cache__hold cache positions)` — the cache counted as having been written positions times since it held none, by a verb that writes its rows itself (a prompt's rows) or by none (0, a conversation from nothing): a ring holds positions, its oldest written over past its capacity; a cache that is no ring holds up to its capacity
- **2.17.4** `(nn__kv_cache__keys cache head)` — key-value head head's keys: a matrix of the cache's capacity in rows, head_dimension columns, in its format, its rows read up to the cache's length where a list of products runs it
- **2.17.5** `(nn__kv_cache__length cache)` — the positions the cache holds, an integer: its count, up to its capacity
- **2.17.6** `(nn__kv_cache__spill from to scratch)` — the oldest position of from, a full ring — the row its next write takes — written into to as nn__kv_cache__write writes it: halves as they are, TurboQuant rows decoded first into scratch (2 · key_value_heads · head_dimension halves: the key's, then the value's) by nn's decoder (nn__matrix__convert_tq_tqfp16)
- **2.17.7** `(nn__kv_cache__values cache head)` — key-value head head's values, as nn__kv_cache__keys answers its keys
- **2.17.8** `(nn__kv_cache__write cache key value [signs])` — a position's key and value, key_value_heads · head_dimension halves each, into the cache's next slot (a ring's oldest at its capacity) in its format; the cache then holds one more, up to its capacity

## 3 `ai_qwen_3` — Qwen 3.5, 3.6 and 3.8 as verbs

### 3.0 its own words

- **3.0.1** `(ai_qwen_3__attention x planes pos h1)` — pos is this token's position: its cache row, and the length
- **3.0.2** `(ai_qwen_3__attention_rows x planes first h1 rows [positions sections] [group])` — h1: the cache's rows first .. first + rows, at those positions or at positions'
- **3.0.3** `(ai_qwen_3__attention_tiered x planes pos h1 [residual])` — · *"the most recent quarter, excluding the first 256 tokens and the most recent 4k tokens"*
- **3.0.4** `(ai_qwen_3__attention_tiered_rows xs planes first h1s n)` — a prompt's rows through the tiered cache: the tiered table, then the rows' scratch and angles, a window the cache's fp16 positions are gathered into in order (keys, values), and the rows' residuals (three a row)
- **3.0.5** `(ai_qwen_3__deltanet x planes h1)` — *no comment says what it does*
- **3.0.6** `(ai_qwen_3__deltanet_n xs planes h1s n [keep_state keep_window])` — h1s: ai_qwen_3__deltanet for n positions in turn (1 … 4), their rows HIDDEN apart in xs and h1s — a draft's check, the next position and the draft after it at once
- **3.0.7** `(ai_qwen_3__deltanet_rows x planes h1 rows [group])` — h1, rows positions after the state's
- **3.0.8** `(ai_qwen_3__experts hand picks planes routed)` — the routed experts, where they live
- **3.0.9** `(ai_qwen_3__experts_down hand picks planes act other routed)` — routed: H halves, this part's H/P rows of Σ_j w[j] · down_j(rotate(act + other)) in their places and ZERO elsewhere — or, A's values apart, K·H floats and K more, each pick's rows of its value in its slot and, from the part that holds the first row, its weight beside the slots THE ZEROS ARE THE GATHER: the parts' …
- **3.0.10** `(ai_qwen_3__experts_rows hands planes routed n [nn__expert_tier])` — routed: for each of n hand rows, Σ_j w_j · down_j( swiglu(gate_up_j(x))) over its picks, a row of routed each, as nn runs a chunk's routed experts: EXPERT-MAJOR, each expert the chunk used run once over the rows that picked it — on the CPU in integers, a card's tier's exactly
- **3.0.11** `(ai_qwen_3__experts_sum products [others] picks planes routed)` — routed: a position's picks' values and weights, which each worker computing them left apart (its experts table's cell 4), added once in ascending expert index into routed — others, where it is handed, another worker's slots added in, each slot one worker's and the other's 0
- **3.0.12** `(ai_qwen_3__experts_up hand picks planes act)` — act: K × I halves, this part's I/P of each expert's activations in their places and ZERO everywhere else experts_down (ai_qwen_3__experts_down hand picks planes act other routed) -> routed: H halves, this part's H/P rows of Σ_j w[j] · down_j(rotate(act + other)) in their places and ZERO elsewhere — or, A's values …
- **3.0.13** `(ai_qwen_3__moe h1 planes out)` — out = h1 + MoE(h1), the layer's second residual included
- **3.0.14** `(ai_qwen_3__moe_n h1s planes outs n)` — outs: ai_qwen_3__moe for n positions (1 … 4), their rows HIDDEN apart — a draft's check
- **3.0.15** `(ai_qwen_3__moe_rows h1 planes out rows)` — out = h1 + MoE(h1), row by row, over the fused verb's table and its three streaming cells
- **3.0.16** `(ai_qwen_3__post_expert h1 hand routed planes out)` — the shared down, the gate, the sums, the residual
- **3.0.17** `(ai_qwen_3__post_expert_rows h1s hands routed planes outs n)` — outs: post_expert for each of n rows
- **3.0.18** `(ai_qwen_3__pre_expert h1 planes hand picks)` — the structure card's half before the experts
- **3.0.19** `(ai_qwen_3__pre_expert_rows h1s planes hands n)` — hands: pre_expert for each of n rows, its picks into its hand row
- **3.0.20** `(ai_qwen_3__prefetch x pre_planes ex_planes)` — x
- **3.0.21** `(ai_qwen_3__stream_counts which)` — the count: 0 bytes streamed, 1 ns copying, 2 ns waiting on the card
- **3.0.22** `(ai_qwen_3__vision_block x positions table rows)` — a block over a picture's rows patches, its residual x in place: LayerNorm -> q, k, v (with their bias) -> the axial rotary from positions (a patch's row and column, two uint32) -> every patch to every patch -> the projection, added; LayerNorm -> the MLP (GELU's tanh form), added — the MLP CHUNK rows a step, so its …
- **3.0.23** `(ai_qwen_3__vision_embed pixels pos table rows x)` — a picture's patches (pixels, a row of 3 x 2 x 16 x 16 halves a patch) through the patch embedding, its bias and the position table's rows for them (pos, a row a patch) into x
- **3.0.24** `(ai_qwen_3__vision_merger x table rows out)` — the tower's last word: LayerNorm a patch, MERGE neighbouring patches (in the processor's order, already side by side) as one row, -> GELU's erf form -> the text model's width, a row of out a token

## 4 `ai_z__glm_5_3` — GLM 5.3 Flash as verbs

### 4.0 its own words

- **4.0.1** `(ai_z__glm_5_3__close streams table * routed)` — the MoE site, one table for its three card verbs
- **4.0.2** `(ai_z__glm_5_3__close_rows streams table routed carries n work [group sums])` — streams
- **4.0.3** `(ai_z__glm_5_3__experts hand picks table routed)` — on a worker that holds routed experts: those numbered first up to first + count, in its collection as id - first
- **4.0.4** `(ai_z__glm_5_3__experts_rows hands table routed n [nn__expert_tier])` — routed: for each of n hand rows, Σ w_j · down_j(swiglu( gate_up_j(x))) over its picks this worker holds, a row of routed each — as nn runs a chunk's routed experts: EXPERT-MAJOR, each held expert the chunk used run once over every row that picked it, each pick's down in a sum of its own and the rows added in pick …
- **4.0.5** `(ai_z__glm_5_3__kda streams table)` — Kimi Delta Attention
- **4.0.6** `(ai_z__glm_5_3__kda_rows streams table n work [group sums])` — streams
- **4.0.7** `(ai_z__glm_5_3__mla streams table pos)` — latent attention over a cache of rotated latents
- **4.0.8** `(ai_z__glm_5_3__mla_rows streams table first n work [group sums])` — streams: row t is position first + t
- **4.0.9** `(ai_z__glm_5_3__mlp streams table)` — the dense MLP of the first layers
- **4.0.10** `(ai_z__glm_5_3__mlp_rows streams table n work [group sums])` — streams
- **4.0.11** `(ai_z__glm_5_3__route streams table hand picks)` — · (ai_z__glm_5_3__shared hand table) · (ai_z__glm_5_3__close streams table routed) — the MoE site, one table for its three card verbs
- **4.0.12** `(ai_z__glm_5_3__route_rows streams table hands carries n work)` — hands
- **4.0.13** `(ai_z__glm_5_3__shared hand table)` — · (ai_z__glm_5_3__close streams table routed) — the MoE site, one table for its three card verbs
- **4.0.14** `(ai_z__glm_5_3__vision_block x positions table rows)` — a block over a picture's rows patches, its residual x in place: RMSNorm -> q, k, v (with their bias) -> each head's q and k RMSNormed -> the axial rotary from positions (a patch's row and column, two uint32) -> every patch to every patch -> the projection (with its bias), added; RMSNorm -> gate and up (with their …
- **4.0.15** `(ai_z__glm_5_3__vision_embed pixels table rows x)` — a picture's patches (pixels, a row of 3 x 2 x 14 x 14 halves a patch) through the patch embedding and its bias into x
- **4.0.16** `(ai_z__glm_5_3__vision_tail x table rows out)` — the tower's last word: RMSNorm a patch; MERGE neighbouring patches (in the processor's order, side by side) as one row through the downsampling (16 bits, its columns laid out for the patches as they lie) and its bias; then the merger — a projection, LayerNorm (with its bias), GELU's erf form, the clamped SwiGLU — …

## 5 `ai_qwen_image` — Qwen-Image 2.1's diffusion transformer, a block a verb

### 5.0 its own words

- **5.0.1** `(ai_qwen_image__block x mod cs limits table rows first prefix)` — the block over the sequence's rows first .. first + rows, their residual x in place (a row of HIDDEN halves each): h = LN(x)·w₁; q, k, v = W·h; q and k normed a head (RMSNorm) and turned by the row's angles (cs, the sequence's rotary table: a row of HEAD_DIM floats, the cosines then the sines); every row to the keys …
- **5.0.2** `(ai_qwen_image__conv x y table H W)` — y: the convolution of x (H x W of C) into y, by nn's nn__convolution__unfold_rows and the product of its rows a chunk at a time, plus the bias
- **5.0.3** `(ai_qwen_image__latents latents x table rows from first)` — a picture's latent rows into the sequence: x's rows first .. = W_img·l, l latents' rows from .., rows of CHANNELS halves
- **5.0.4** `(ai_qwen_image__out x scale prediction latents table rows first dsigma)` — the step's end over x's rows first .., the picture's: prediction = W_proj·(LayerNorm(x)·scale), rows of CHANNELS; latents += dsigma·prediction, the flow's Euler step
- **5.0.5** `(ai_qwen_image__text encoder x table rows from first)` — a run of the prompt's text rows into the sequence: x's rows first .. = W_out·gelu_tanh(W_in·(RMSNorm(e)·(1 + w))), e encoder's rows from .., rows of CONTEXT halves
- **5.0.6** `(ai_qwen_image__time sinusoids step mod row scale table)` — the modulation of the timestep whose sinusoid is row step of sinusoids (FREQ halves a row: cos(1000·t·fₖ), then sin, as the runtime writes them): temb = W₂·silu(W₁·sinusoid); mod's row row (0 the prompt's, 1 the picture's
- **5.0.7** `(ai_qwen_image__vae_attention x table H W)` — x: the middle block's one head over every pixel — x += the projection of softmax(q·kᵀ / √C)·v, q, k and v 1 x 1 convolutions of x normed (γ) — as products: the scores a row of N = H·W halves each, each row's softmax, the values turned to columns

## 6 `ai_deepseek_4` — DeepSeek-V4.1 as verbs

### 6.0 its own words

- **6.0.1** `(ai_deepseek_4__attention streams table pos)` — every head of the query over the window's ring of rows, a sink a head
- **6.0.2** `(ai_deepseek_4__attention_rows streams table first n amixes bmixes work [group sums])` — streams
- **6.0.3** `(ai_deepseek_4__close streams * table routed)` — the MoE site, one table for its three card verbs
- **6.0.4** `(ai_deepseek_4__close_rows streams table xrows routed n bmixes work [group sums])` — streams
- **6.0.5** `(ai_deepseek_4__engram streams table)` — the n-gram memory's write into the streams, before the layer's attention site
- **6.0.6** `(ai_deepseek_4__experts hand picks table routed)` — on a worker that holds routed experts: those numbered first up to first + count, in its collection as id - first
- **6.0.7** `(ai_deepseek_4__experts_rows hands table routed n [nn__expert_tier])` — routed: for each of n hand rows, Σ w_j · down_j(swiglu(gate_up_j(x))) over its picks this worker holds, a row of routed each — as nn runs a chunk's routed experts: expert-major, each pick's down in a sum of its own and the rows added in pick order
- **6.0.8** `(ai_deepseek_4__route streams table hand picks)` — · (ai_deepseek_4__shared hand table) · (ai_deepseek_4__close streams table routed) — the MoE site, one table for its three card verbs
- **6.0.9** `(ai_deepseek_4__route_rows streams table hands n amixes bmixes xrows work)` — hands
- **6.0.10** `(ai_deepseek_4__shared hand table)` — · (ai_deepseek_4__close streams table routed) — the MoE site, one table for its three card verbs
- **6.0.11** `(ai_deepseek_4__vision_block x positions table rows)` — a block over a picture's rows patches, its residual x in place: RMSNorm -> q, k, v (with their bias) -> the axial rotary from positions (a patch's row and column, two uint32) on q and k -> every patch to every patch -> the projection (with its bias), added; RMSNorm -> gate and up, one matrix of the two (gate's rows, …
- **6.0.12** `(ai_deepseek_4__vision_embed pixels table rows x)` — a picture's patches (pixels, a row of 3 x 14 x 14 halves a patch, channel by channel) through the patch embedding and its bias into x
- **6.0.13** `(ai_deepseek_4__vision_tail x table h w out)` — the tower's last norm over its h x w patches, then the aligner: each 3 x 3 block of patches (the picture's last rows and columns padded with zeros to whole blocks) as one row of nine patches side by side — the block's top row first, a patch's channels together — through the first map (its columns in that order) and …

## 7 `ai_qwen_4` — Qwen3.8-Flash-Next's layer sites, a verb each

### 7.0 its own words

- **7.0.1** `(ai_qwen_4__attention m table kc vc ik ip pos y shape)` — y: Qwen Sparse Attention's layer — q (with its gate), k and v of m, each head's q and k normed and roped on its first ROT, k and v into the cache at pos; the indexer's map of m, its key into ik's row pos (ID halves a position) and, where pos ends a block of RATIO positions, the block's key into ip's row pos / RATIO: …
- **7.0.2** `(ai_qwen_4__attention_rows m table kc vc ik ip first n y shape)` — y: positions first .. first + n, every row's key and value into the cache, its indexer key into ik and every block the chunk ends into ip, before any row's query reads them; row r attending 0 … first + r while every block is chosen, past that its own choice, as the position's verb — the shape's SPARSE rows at once, …
- **7.0.3** `(ai_qwen_4__deltanet m table s32 cwin y shape)` — y: the Gated DeltaNet's layer at one position — its projections, β = σ(b) and g = −exp(A_log)·softplus(a + dt_bias), the short conv, every head's step in one launch with its output gated by σ(z), the output projection
- **7.0.4** `(ai_qwen_4__deltanet_rows m table s32 cwin y n shape)` — y: n positions after the state's
- **7.0.5** `(ai_qwen_4__gated_pre streams table site into inj shape)` — into: the gated residual's before-step over the four fp32 streams — each stream normed by its slice of the gain, the mix's two maps, the weighted mean into into (H halves) and, where inj is a buffer, the four injection weights into it (2·σ(¼·W·n)); inj 0 for none (the last mixer's)
- **7.0.6** `(ai_qwen_4__gated_pre_rows streams table site into inj n shape)` — into: n rows of the fp32 streams (a row S floats) into n rows of H, and inj n rows of STREAMS halves (or 0)
- **7.0.7** `(ai_qwen_4__inject_rows streams y inj n shape)` — streams: row r's streams += inj_r · y_r, a row of inj STREAMS halves; the shape's MIX a 24-float mix a row, its comb the identity
- **7.0.8** `(ai_qwen_4__ngram_rows rows ngram_rows base table history first n shape)` — rows: the n-gram site over rows base … base + n of rows (S floats a row) and ngram_rows (H halves a row), at positions first … first + n: the key and value maps a GEMM each, DeepSeek's gate a launch a row, the gated values (the streams after the gate less before it) each stream normed into history's rows first … …
- **7.0.9** `(ai_qwen_4__route m mr table logits picks hand k shape)` — picks: m rotated into mr, the router into logits (the experts' count), mr into the hand's first H halves, then the k likeliest into picks (a node array) and their softmax into the hand after it — nn__vector__top_k's, which waits for its kernel, so the CPU reads the picks next; the hand's copy is queued before it
- **7.0.10** `(ai_qwen_4__route_rows m mr table logits hands n shape)` — logits: m rotated into mr, the router over every row into logits (n rows of the experts' count), and each row's mr into its hand row (HAND_ROW bytes a row) — the picks are the program's (nn__matrix__top_k)
- **7.0.11** `(ai_qwen_4__shared x xr table out shape)` — out: the shared expert over x (xr it rotated), gated by σ of its own gate
- **7.0.12** `(ai_qwen_4__shared_rows x xr table out n shape)` — out

## 8 `ai_thinkingmachines__inkling_2` — Inkling 2's own verbs

### 8.0 its own words

- **8.0.1** `(ai_thinkingmachines__inkling_2__after_experts layer application work routed)` — Three tables: the LAYER's weights (24 of them), the APPLICATION's own memory (48: a loop layer is applied three times, each with its own cache), and the WORK every application shares — the stream, the block states, the buffers a site leaves its answer in, the model's shape
- **8.0.2** `(ai_thinkingmachines__inkling_2__after_experts_rows layer application work routed n)` — The two verbs over n positions from first — at most ROWS_MAX — the work a chunk's: a table laid as the one above, whose STREAM, STATES, PASS_STATES, MESSAGES, HAND, RESIDUAL and ATTENTION_ANSWER hold a row a position — a position's states STATES__ROWS rows of them, its hand a HAND__ROW, its picks in it — and whose …
- **8.0.3** `(ai_thinkingmachines__inkling_2__before_experts layer application work with_messages pos ring_row picks [group])` — (ai_thinkingmachines__inkling_2__after_experts layer application work routed) Three tables: the LAYER's weights (24 of them), the APPLICATION's own memory (48: a loop layer is applied three times, each with its own cache), and the WORK every application shares — the stream, the block states, the buffers a site leaves …
- **8.0.4** `(ai_thinkingmachines__inkling_2__before_experts_rows layer application work with_messages first n [group])` — (ai_thinkingmachines__inkling_2__after_experts_rows layer application work routed n) The two verbs over n positions from first — at most ROWS_MAX — the work a chunk's: a table laid as the one above, whose STREAM, STATES, PASS_STATES, MESSAGES, HAND, RESIDUAL and ATTENTION_ANSWER hold a row a position — a position's …
- **8.0.5** `(ai_thinkingmachines__inkling_2__experts hand picks table routed)` — THE ROUTED EXPERTS, WHERE THEY LIVE The hand is what the card hands the worker for one position, in halves: [ the experts' input, rotated · H ][ the router's weights · 16 ]
- **8.0.6** `(ai_thinkingmachines__inkling_2__experts_rows hands n table routed [nn__expert_tier])` — routed: the same for a chunk's n positions — or a slice's, SLICE_ROWS_MAX at most — hands a HAND__ROW a position with its picks in it, routed a row a position — nn's rows routine, every expert the chunk picked run once over the rows that picked it
- **8.0.7** `(ai_thinkingmachines__inkling_2__experts_rows_sum products [others] n table routed)` — routed: a chunk's n rows of picks' products, which each worker computing them left apart (a row's picks by expert index), summed a row at a time into routed — others, where it is handed, another worker's slots added in
- **8.0.8** `(ai_thinkingmachines__inkling_2__experts_sum products [others] picks table routed)` — routed: a position's picks' products, which each worker computing them left apart (the table's cell 4), summed in ascending expert index into routed — others, where it is handed, another worker's slots added in

## 9 `ai_baidu__ernie_5_5` — ERNIE 5.5's own verbs

### 9.0 its own words

- **9.0.1** `(ai_baidu__ernie_5_5__after_experts layer state work routed)` — (ai_baidu__ernie_5_5__dense_layer layer state work pos) a layer whose MLP is dense: both, and no experts (ai_baidu__ernie_5_5__head work head logits) the streams into the logits Three tables: the LAYER's weights, the layer's own STATE — what its attention keeps of the positions before — and the WORK every layer …
- **9.0.2** `(ai_baidu__ernie_5_5__after_experts_rows layer state work routed n)` — routed: the same for a chunk's n positions, work its table and routed a row of the latent a position
- **9.0.3** `(ai_baidu__ernie_5_5__before_experts layer state work pos picks)` — (ai_baidu__ernie_5_5__after_experts layer state work routed) (ai_baidu__ernie_5_5__dense_layer layer state work pos) a layer whose MLP is dense: both, and no experts (ai_baidu__ernie_5_5__head work head logits) the streams into the logits Three tables: the LAYER's weights, the layer's own STATE — what its attention …
- **9.0.4** `(ai_baidu__ernie_5_5__before_experts_rows layer state work first n)` — work: positions first … first + n − 1 up to the layer's experts, work a chunk's table: each row's handed input with its picks in it, as experts_rows reads them
- **9.0.5** `(ai_baidu__ernie_5_5__dense_layer layer state work pos)` — a layer whose MLP is dense: both, and no experts (ai_baidu__ernie_5_5__head work head logits) the streams into the logits Three tables: the LAYER's weights, the layer's own STATE — what its attention keeps of the positions before — and the WORK every layer shares: the four streams, the two sites' mixes, the handed …
- **9.0.6** `(ai_baidu__ernie_5_5__dense_layer_rows layer state work first n)` — work: the same for positions first … first + n − 1, work a chunk's table
- **9.0.7** `(ai_baidu__ernie_5_5__experts handed_input picks table routed)` — THE ROUTED EXPERTS, WHERE THEY LIVE The handed input is what the card hands the worker for one position, in halves: [ the experts' input — the latent — rotated · H ][ the router's weights · 16 ]
- **9.0.8** `(ai_baidu__ernie_5_5__experts_rows handed_inputs n table routed [nn__expert_tier])` — routed: the same for a chunk's n positions — or a slice's, SLICE_ROWS_MAX at most — handed_inputs a HAND__ROW a position with its picks in it, routed a row a position — nn's rows routine, every expert the chunk picked run once over the rows that picked it
- **9.0.9** `(ai_baidu__ernie_5_5__experts_rows_sum products [others] n table routed)` — routed: a chunk's n rows of picks' products, which each worker computing them left apart (a row's picks by expert index), summed a row at a time into routed — others, where it is handed, another worker's slots added in
- **9.0.10** `(ai_baidu__ernie_5_5__experts_sum products [others] picks table routed)` — routed: a position's picks' products, which each worker computing them left apart (the table's cell 4), summed in ascending expert index into routed — others, where it is handed, another worker's slots added in
- **9.0.11** `(ai_baidu__ernie_5_5__head work head logits)` — the streams into the logits Three tables: the LAYER's weights, the layer's own STATE — what its attention keeps of the positions before — and the WORK every layer shares: the four streams, the two sites' mixes, the handed input, the model's shape

---

5 verbs with no comment that says what they do: `sys__funcall`, `nn__package__init`, `nn__vector__partials_reduce`, `nn__partials__join`, `ai_qwen_3__deltanet`

7 verbs MARKED FOR RETIREMENT, their comment's first words: 2.3.1 `nn__kv__reference`, 2.4.1 `nn__swiglu__combine`, 2.7.1 `nn__turboquant__gemv`, 2.7.2 `nn__turboquant__gemv_n`, 2.9.1 `nn__hadamard__blocks`, 2.9.2 `nn__hadamard__rotate`, 2.10.1 `nn__expert__multiply_fp16`

9 verbs RETIRED ONCE COMPOSABLE, fused for no advantage of the hardware's: 2.5.6 `nn__vector__attention_decode`, 2.5.13 `nn__vector__attention_hyper_connection_pre`, 2.5.14 `nn__vector__attention_hyper_connection_pre_fp32`, 2.5.19 `nn__vector__attention_residual`, 2.5.20 `nn__vector__attention_residual_tq`, 2.5.24 `nn__vector__clamp_silu_multiply`, 2.5.50 `nn__vector__gate_tanh`, 2.5.98 `nn__vector__silu_multiply`, 2.5.99 `nn__vector__softcap_silu_multiply`
