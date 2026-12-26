;; THE LOAD PROGRAMS' SHARED PROCEDURES — what every family's load program calls to stand its model up from the pack the
;; start hands it (▶ program_boot.py): a fault kept, a name bound, a record read by its name, a slot of a collection
;; filled from a file, the buffers and vectors made, the rotation's signs, the arrays a layer each. Read before the
;; family's own load program (lisp/mistral3_load.lisp, lisp/qwen3_5_load.lisp), which defines `(load)`.
;;
;; What the start binds before this file is read (▶ program_boot.py `start`):
;;   PACK_LAYER_FILES PACK_LAYER_FILE_COUNT PACK_GLOBAL_FILE — the pack's files, open, a layer's at its number
;;   PACK_RECORD_NAMES PACK_RECORD_COUNT — the records' names of the layers this machine runs, sorted, each once
;;   records__<layer> — a layer's records, a node array a cell a name of PACK_RECORD_NAMES (0 where it has none);
;;                   record__global__<name> — a global record: each (data_at data_bytes scales_at scales_bytes bits rows
;;                   columns row_bytes); experts__<name> — a routed layer's experts' shape, (rows row_bytes) of all of
;;                   them, whose records are the CPU worker's
;;   PACK_CONFIG_FILE — the pack's config.json, open; OPTIONS — the boot's options as the family resolved them, a
;;                   dictionary (▶ program_boot.py `start`; read by `read_config`, `read_options`)
;;   RUN RUN_LAYERS — how many layers this machine runs, and their numbers; SLOT_ALIGNMENT — a slot's halves' alignment
;;   CARD_DEVICE — the card the computation runs on, its family's device
;;   ON_PROCESSOR — #t where the computation's worker is a processor (no card): its memory the host's RAM
;;   PLAN_CLASS_BYTES PLAN_CLASS_COUNTS — the plan's buffer classes, each one's bytes and count in nn's order, to check
;;                   the program's own against (▶ `classes_planned`); PLAN_COLLECTIONS
;;                   PLAN_COLLECTION_COUNT PLAN_CACHE_BYTES the plan's collections and arena, to check the program's
;;                   own against
;;                   (▶ `make_element_cache`)
;; and the family's `(load)` binds LOAD_FAULT, 0 until a step goes wrong.


;; ── a fault kept, a name bound ───────────────────────────────────────────────────────────────────────────────────────
;; the first fault the load met (LOAD_FAULT): a step that went wrong is kept and the load goes on to its end, which
;; answers it
(defun (expect value)
  (begin (if (sys__error__is value)
             (if (eq? LOAD_FAULT 0) (set! LOAD_FAULT value) 0)
             0)
         value))

(defun (bind name value)
  (sys__closure_bindings__add 0 name (expect value)))

;; a node array of `count` cells, each nothing until set — the node array's own maker, over the base create
;; (⚖ 2026-12-23 "can be a defun over the base create")
(defun (sys__node_array__make count)
  (sys__object__create sys__node_array count))

;; a byte count rounded up to a slot's alignment (▶ nn_load_bundle.py `align_up`)
(defun (aligned bytes)
  (* (sys__int__quotient (+ bytes (- SLOT_ALIGNMENT 1)) SLOT_ALIGNMENT) SLOT_ALIGNMENT))


;; ── the model's config and the boot's options (NN-327) ──────────────────────────────────────────────────────────────
;; ⚖ 2026-12-23 "reading the model's config should be a backlog item, from sys__file__read to mapping the json into a
;;   dictionary of key value pairs it should be doable and also make the translation from the boot option possible": the
;;   pack's config.json read into a dictionary (`sys__json__parse`: an object a dictionary keyed by the names its keys
;;   spell, an array a node array), and the boot's options a dictionary the start makes (OPTIONS) — so a program takes
;;   what the pack holds from the pack. CONFIG the whole file; TEXT_CONFIG the text model's, under `text_config` where the
;;   model has a vision tower (as model_folder.py's `config` reads it).
(defun (read_config)
  (let ((config (expect (sys__json__parse (sys__file__read_text PACK_CONFIG_FILE)))))
    (bind 'CONFIG config)
    (bind 'TEXT_CONFIG (config_value config 'text_config config))))

;; a dictionary's value at a key, or `otherwise` where it holds none (Python's `.get(key, otherwise)`)
(defun (config_value dictionary key otherwise)
  (if (sys__dictionary__has dictionary key) (sys__dictionary__get dictionary key) otherwise))

;; the first of two dictionaries' values at a key, else the second's, else `otherwise`
(defun (config_either first second key otherwise)
  (config_value first key (config_value second key otherwise)))

;; whether the model's norms are zero-centered — `(1 + w)·x` — by its type, the text model's else the file's (▶
;; nn_load_bundle.py `ZERO_CENTERED`, `Bundle._norm_offset`)
(defun (zero_centered)
  (let ((type (config_value TEXT_CONFIG 'model_type (config_value CONFIG 'model_type 'none))))
    (if (sys__string__begins_with type 'qwen3_5) #t
        (if (sys__string__begins_with type 'qwen3_next) #t
            (if (sys__string__begins_with type 'qwen4_exp) #t
                (sys__string__begins_with type 'qwen4_moe))))))

;; whether a record is a norm's gain (▶ nn_load_bundle.py `is_norm`): a name ending `norm_weight`, or Flash-Next's n-gram
;; norms; the DeltaNet's gated norm, `linear_attn_norm_weight`, keeps its plain `w` (`GAIN_EXEMPT`)
(defun (gained_norm name)
  (if (sys__string__equal name 'linear_attn_norm_weight) #f
      (if (sys__string__ends_with name 'norm_weight) #t
          (if (sys__string__ends_with name 'norm_key_weight) #t
              (if (sys__string__ends_with name 'norm_query_weight) #t
                  (sys__string__ends_with name 'norm_conv_weight))))))

;; NORM_OFFSET (1 where the norms are zero-centered, else 0), and GAINED GAINED_COUNT — the records of PACK_RECORD_NAMES
;; whose gain holds one plus its weight, none where the norms are plain
(defun (gained_norms)
  (let ((gained (sys__node_array__make PACK_RECORD_COUNT)) (count 0) (index 0) (offset (zero_centered)))
    (if offset
        (while '(< index PACK_RECORD_COUNT)
               '(let ((name (nth PACK_RECORD_NAMES index)))
                  (if (gained_norm name)
                      (begin (sys__node_array__set gained count name) (set! count (+ count 1)))
                      0)
                  (set! index (+ index 1))))
        0)
    (bind 'NORM_OFFSET (if offset 1 0))
    (bind 'GAINED gained)
    (bind 'GAINED_COUNT count)))

;; the options every load program reads (▶ program_boot.py `start`): MAX_CONTEXT, and ELEMENT_CACHE_SLICES the element
;; cache's S (`expert_slices`)
(defun (read_options)
  (begin
    (bind 'MAX_CONTEXT (sys__dictionary__get OPTIONS 'max_context))
    (bind 'ELEMENT_CACHE_SLICES (sys__dictionary__get OPTIONS 'expert_slices))))


;; ── the pack's records ───────────────────────────────────────────────────────────────────────────────────────────────
;; a record of the pack, by its layer and its name: (data_at data_bytes scales_at scales_bytes bits rows columns row_bytes)
(defun (record layer name)
  (nth (layer_records layer) (record_index name)))

;; a layer's records, a cell a name of PACK_RECORD_NAMES, 0 where it has none (▶ program_boot.py `start`)
(defun (layer_records layer)
  (sys__string__to_verb (sys__string__concatenate 'records__ layer)))

(defun (global_record name)
  (sys__string__to_verb (sys__string__concatenate 'record__global__ name)))

;; whether a layer has a record of that name
(defun (record_held layer name)
  (if (eq? (nth (layer_records layer) (record_index name)) 0) #f #t))

;; where a name stands in PACK_RECORD_NAMES
(defun (record_index name)
  (let ((index 0))
    (while '(if (< index PACK_RECORD_COUNT) (if (sys__string__equal (nth PACK_RECORD_NAMES index) name) #f #t) #f)
           '(set! index (+ index 1)))
    (if (< index PACK_RECORD_COUNT) index (expect (sys__error__refuse (sys__string__concatenate 'the_pack_has_no_record_ name))))))

;; a TurboQuant matrix's datatype for its width
(defun (turboquant_datatype bits)
  (if (eq? bits 8) nn__matrix__datatype__tq8
      (if (eq? bits 4) nn__matrix__datatype__tq4
          (if (eq? bits 5) nn__matrix__datatype__tq5
              (if (eq? bits 3) nn__matrix__datatype__tq3
                  (if (eq? bits 2) nn__matrix__datatype__tq2
                      (if (eq? bits 1) nn__matrix__datatype__tq1
                          (expect (sys__error__refuse (sys__string__concatenate 'no_turboquant_matrix_of_ bits '_bits))))))))))

;; a matrix's width, the same in every layer this machine runs that has it
(defun (bits_of name)
  (let ((layer_place 0) (bits 0))
    (while '(< layer_place RUN)
           '(let ((layer (nth RUN_LAYERS layer_place)))
              (if (record_held layer name)
                  (if (eq? bits 0)
                      (set! bits (nth (record layer name) 4))
                      (if (eq? (nth (record layer name) 4) bits)
                          0
                          (expect (sys__error__refuse (sys__string__concatenate name '_is_packed_at_two_widths_across_the_layers)))))
                  0)
              (set! layer_place (+ layer_place 1))))
    bits))


;; ── the records read into card memory ───────────────────────────────────────────────────────────────────────────────
;; ⭐ A RECORD'S SPAN READ FROM THE FILE STRAIGHT INTO ITS PLACE by the worker's family (`nn__buffer__read_file`), the pack's
;;   files open through the system's cache (▶ program_boot.py). ⛳ MEASURED (the M4 records): past a warm cache — the
;;   handle's direct descriptor — the 27B's records took 53 s; through two staging regions of registered RAM and a copy on
;;   the card each they took 5.9 s on the MI50 and the 14B's 11.3 s on the Arc Pro B70, whose copies out of mapped RAM are
;;   slow; the family's own read, through the cache, is the measure below.
(defun (read_span file at into)
  (expect (nn__buffer__read_file into file at)))


;; ── the element cache ────────────────────────────────────────────────────────────────────────────────────────────────
;; ⭐ THE ELEMENT CACHE IS THE PROGRAM'S (v4 part 3, M4; ⚖ 2026-12-24 "the program works out the element cache's
;;   collections itself"): the family's `plan_collections` works its collections out from the pack's records and the
;;   options — each (up_bytes down_bytes slots lendable anchored), COLLECTIONS, and the arena they lie in,
;;   ELEMENT_CACHE_BYTES — then `make_element_cache` asks the card's budget whether it holds them (`sys__memory__available`),
;;   reserves a region of the card's memory and makes the cache over it with `nn__element_cache__create`, in pipeline mode,
;;   ELEMENT_CACHE_SLICES slices (the `expert_slices` option: 1 is built, past it refused NCSL). While Python's boot stands
;;   beside the program's the start hands its plan's too (PLAN_COLLECTIONS, PLAN_CACHE_BYTES, ▶ family_base.py
;;   `program_element_cache`), and the program refuses where its own differ. The boot text names no arena and no
;;   collection; an element's slot is then taken from the cache (`nn__element_cache__slot`) and its tensors viewed where
;;   they lie.

;; a collection: a slot's two halves, how many slots, how many of them the tier may be lent; never evicted
(defun (collection up_bytes down_bytes slots lendable)
  (sys__node_array__of up_bytes down_bytes slots lendable 1))

;; a slot's bytes, its two halves each on the slots' alignment (▶ nn_load_bundle.py `SlotPlan`)
(defun (slot_bytes up_bytes down_bytes) (+ (aligned up_bytes) (aligned down_bytes)))

;; the arena of the `count` collections: their slots, and 256 MiB above them, in whole MiB (▶ qwen3_5.py `device_params`)
(defun (arena_of collections count)
  (let ((index 0) (bytes 268435456))
    (while '(< index count)
           '(let ((one (nth collections index)))
              (set! bytes (+ bytes (* (slot_bytes (nth one 0) (nth one 1)) (nth one 2))))
              (set! index (+ index 1))))
    (* (sys__int__quotient bytes 1048576) 1048576)))

;; whether two tables of `count` collections are the same, cell by cell
(defun (same_collections mine theirs count)
  (let ((index 0) (same #t))
    (while '(if same (< index count) #f)
           '(let ((cell 0))
              (while '(< cell 5)
                     '(begin (if (eq? (nth (nth mine index) cell) (nth (nth theirs index) cell)) 0 (set! same #f))
                             (set! cell (+ cell 1))))
              (set! index (+ index 1))))
    same))

;; the larger of two counts
(defun (larger first second) (if (< first second) second first))

;; ── the buffer classes, worked out by the program (⚖ 2026-12-24 *"the program works out the element cache's collections
;;    itself"*, device_params reduced to the budget) ─────────────────────────────────────────────────────────────────
;; a table of nn's eight classes in their order — the card's five, the RAM's three — each `(bytes count)`, none yet
(defun (class_table)
  (let ((table (sys__node_array__make 8)) (class 0))
    (while '(< class 8) '(begin (sys__node_array__set table class (sys__node_array__of 0 0)) (set! class (+ class 1))))
    table))

;; class `class` of the table sized: `count` buffers of `bytes`
(defun (class_sized table class bytes count)
  (sys__node_array__set table class (sys__node_array__of bytes count)))

;; a buffer more in the card's class a buffer of `bytes` is taken from — the smallest that fits, the first of two the same
;; size, as nn's `getnew` takes one (▶ qwen3_5.py `_pools`)
(defun (class_asked table bytes)
  (let ((class 0) (chosen -1))
    (while '(< class nn__buffer__class__result)
           '(begin (if (< (nth (nth table class) 0) bytes)
                       0
                       (if (if (< chosen 0) #t (< (nth (nth table class) 0) (nth (nth table chosen) 0))) (set! chosen class) 0))
                   (set! class (+ class 1))))
    (if (< chosen 0)
        (expect (sys__error__refuse (sys__string__concatenate 'a_ bytes '_byte_buffer_fits_none_of_the_card_classes)))
        (sys__node_array__set table chosen (sys__node_array__of (nth (nth table chosen) 0) (+ (nth (nth table chosen) 1) 1))))))

;; the classes `table` worked out bound as BUFFER_CLASS_BYTES and BUFFER_CLASS_COUNTS, what `make_buffer_classes` makes —
;; checked against the plan's where the start handed one (PLAN_CLASS_BYTES, PLAN_CLASS_COUNTS, while Python's plan stands
;; beside the program's)
(defun (classes_planned table)
  (let ((bytes (sys__node_array__make 8)) (counts (sys__node_array__make 8)) (class 0) (same #t))
    (while '(< class 8)
           '(begin (sys__node_array__set bytes class (nth (nth table class) 0))
                   (sys__node_array__set counts class (nth (nth table class) 1))
                   (if (sys__closure_bindings__has 0 'PLAN_CLASS_BYTES)
                       (if (if (eq? (nth bytes class) (nth PLAN_CLASS_BYTES class)) (eq? (nth counts class) (nth PLAN_CLASS_COUNTS class)) #f)
                           0
                           (set! same #f))
                       0)
                   (set! class (+ class 1))))
    (bind 'BUFFER_CLASS_BYTES bytes)
    (bind 'BUFFER_CLASS_COUNTS counts)
    (if same 0 (expect (sys__error__refuse 'the_program_works_out_other_buffer_classes_than_the_plan)))))

;; the `count` collections `plan_collections` worked out, bound with their arena — checked against the plan's where the
;; start handed one
(defun (collections_planned collections count)
  (bind 'COLLECTIONS collections)
  (bind 'ELEMENT_CACHE_BYTES (arena_of collections count))
  (if (sys__closure_bindings__has 0 'PLAN_COLLECTIONS)
      (if (if (eq? count PLAN_COLLECTION_COUNT)
              (if (same_collections COLLECTIONS PLAN_COLLECTIONS count) (eq? ELEMENT_CACHE_BYTES PLAN_CACHE_BYTES) #f)
              #f)
          0
          (expect (sys__error__refuse 'the_program_works_out_other_collections_than_the_plan)))
      0))

;; the memory a worker's own data lies in: a card's memory on a card; on a processor the host's RAM, spread over every NUMA node
;; with a budget (a processor's worker reads it from every socket)
(defun (reserve_working bytes)
  (if ON_PROCESSOR
      (sys__memory__reserve sys__memory__class__host_ram 0 bytes sys__memory__option__interleave)
      (sys__memory__reserve sys__memory__class__card CARD_DEVICE bytes 0)))

;; the memory the program reads where it lies and a card reads too: the registered class on a card; on a processor the host's
;; RAM, as `reserve_working`
(defun (reserve_shared bytes)
  (if ON_PROCESSOR
      (sys__memory__reserve sys__memory__class__host_ram 0 bytes sys__memory__option__interleave)
      (sys__memory__reserve sys__memory__class__registered CARD_DEVICE bytes 0)))

(defun (make_element_cache)
  (if (if ON_PROCESSOR #f (< (sys__memory__available sys__memory__class__card CARD_DEVICE) ELEMENT_CACHE_BYTES))
      (expect (sys__error__refuse (sys__string__concatenate 'the_element_cache_takes_ ELEMENT_CACHE_BYTES
                                                            '_bytes_past_the_card_budget_ (sys__memory__available sys__memory__class__card CARD_DEVICE))))
      (bind 'ELEMENT_CACHE
            (nn__element_cache__create (expect (reserve_working ELEMENT_CACHE_BYTES))
                                       nn__element_cache__mode__pipeline ELEMENT_CACHE_SLICES COLLECTIONS))))


;; ── a row of the cache's table, a slot of a collection, filled from a file ─────────────────────────────────────────
;; the cache's row [layer][type] made, `count` empty places — once a row, before its places are taken
(defun (element_row layer type count)
  (expect (nn__element_cache__create_row ELEMENT_CACHE layer type count)))

;; a slot of `type` given to the place [layer][type][place] of a row made, then a record's two halves read from `file`
;; into it: its codes from the slot's first byte, its scales from `scales_at` (the collection's codes' bytes, aligned) —
;; the order `load_dense` writes them in. Answers the slot's view.
(defun (load_slot layer type place file fields scales_at)
  (let ((slot (expect (nn__element_cache__slot ELEMENT_CACHE layer type place))))
    (read_span file (nth fields 0) (nn__element_cache__view layer type place 0 (nth fields 1)))
    (read_span file (nth fields 2) (nn__element_cache__view layer type place scales_at (nth fields 3)))
    slot))

;; a slot of `type` given to the place [layer][type][place] of a row made, empty — a state's, a cache's. Answers the
;; slot's view.
(defun (empty_slot layer type place)
  (expect (nn__element_cache__slot ELEMENT_CACHE layer type place)))


;; ── the buffers ──────────────────────────────────────────────────────────────────────────────────────────────────────
;; ⭐ THE BUFFER CLASSES ARE THE PROGRAM'S (v4 part 3, M4; ⚖ 2026-12-23 "the buffer classes can exist if they are created
;;   from lisp"): each of nn's classes — the card's five, the RAM three — its BUFFER_CLASS_COUNTS buffers of
;;   BUFFER_CLASS_BYTES bytes, as the load program works them out (`classes_planned`), laid in a carve of one region of the
;;   card's memory for the card's classes and of one region of the registered class for the RAM's, which the card reads
;;   and the program sees; a class of no buffers is not made. The boot text names none. The buffers are then taken from
;;   the classes as the model programs take them as they run (`getnew`), and a result's stamp is its buffer's.
(defun (class_span class)
  (aligned (* (nth BUFFER_CLASS_BYTES class) (nth BUFFER_CLASS_COUNTS class))))

;; the bytes the classes from `first` up to `last` take, each its own carve
(defun (classes_bytes first last)
  (let ((class first) (bytes 0))
    (while '(< class last) '(begin (set! bytes (+ bytes (class_span class))) (set! class (+ class 1))))
    bytes))

;; the classes from `first` up to `last` made, each over a carve of `region` — what the region can still take asked first
(defun (classes_over region first last)
  (let ((class first))
    (while '(< class last)
           '(begin (if (< 0 (nth BUFFER_CLASS_COUNTS class))
                       (if (< (sys__memory__left region) (class_span class))
                           (expect (sys__error__refuse (sys__string__concatenate 'buffer_class_ class '_does_not_fit_what_its_region_has_left)))
                           (expect (nn__buffer__create_block class (expect (sys__memory__carve region (class_span class)))
                                                             (nth BUFFER_CLASS_BYTES class) (nth BUFFER_CLASS_COUNTS class))))
                       0)
                   (set! class (+ class 1))))))

(defun (make_buffer_classes)
  (let ((card_bytes (classes_bytes nn__buffer__class__resid nn__buffer__class__result))
        (ram_bytes (classes_bytes nn__buffer__class__result (+ nn__buffer__class__table 1))))
    (if (< 0 card_bytes)
        (classes_over (expect (reserve_working card_bytes))
                      nn__buffer__class__resid nn__buffer__class__result)
        0)
    (if (< 0 ram_bytes)
        (classes_over (expect (reserve_shared ram_bytes))
                      nn__buffer__class__result (+ nn__buffer__class__table 1))
        0)))

(defun (vector name length datatype)
  (bind name (nn__vector__getnew length datatype)))

(defun (buffer name bytes)
  (bind name (nn__buffer__getnew bytes)))

;; ±1 from the pack's sign plane's first 512 bits, into fp16 `plane` from `at` (▶ family_base.py `rotation_signs`)
(defun (signs_into plane at)
  (let ((signs (global_record '__signs__)))
    (expect (nn__buffer__read_file (nn__vector__view plane at 32) PACK_GLOBAL_FILE (nth signs 0)))
    (expect (nn__vector__signs_from_bits (nn__vector__view plane at 32) (nn__vector__view plane at 512) 1))))

;; the rotation's signs over `halves` halves of `plane` from its first, the 512 again every 512
(defun (signs_across plane halves)
  (let ((block 0))
    (while '(< block (sys__int__quotient halves 512))
           '(begin (signs_into plane (* block 512)) (set! block (+ block 1))))))

;; fp16 `plane`'s first `count` halves the value `value`
(defun (halves_of plane count value)
  (expect (nn__vector__fill (nn__vector__view plane 0 count nn__vector__datatype__fp16) value)))

;; `generate`'s, then the logits, a result, and the sampler's (▶ generate.py `_answer_buffers`, sampling.py `buffers`)
(defun (answer_buffers vocabulary)
  (begin
    (bind 'OUT (sys__node_array__make GENERATE_MOST))
    (bind 'STOP (sys__node_array__make STOPS))
    (vector 'logits_h vocabulary nn__vector__datatype__fp16)
    (buffer 'res 64)
    (bind 'seen (sys__node_array__make SEEN))
    (let ((slot 0))
      (while '(< slot SEEN) '(begin (sys__node_array__set seen slot (- 0 1)) (set! slot (+ slot 1)))))
    (bind 'sample_picks (sys__node_array__make K_MOST))
    (vector 'sample_weights K_MOST nn__vector__datatype__fp16)))


;; ── the arrays a layer each ──────────────────────────────────────────────────────────────────────────────────────────
;; an array a layer of what the procedure `make` names answers for the layer's number, bound by name
(defun (layer_array name make)
  (let ((array (sys__node_array__make RUN)) (layer_place 0))
    (while '(< layer_place RUN)
           '(begin (sys__node_array__set array layer_place (expect (sys__funcall make (nth RUN_LAYERS layer_place))))
                   (set! layer_place (+ layer_place 1))))
    (bind name array)))


;; ── the pack let go ──────────────────────────────────────────────────────────────────────────────────────────────────
(defun (close_pack)
  (let ((layer 0))
    (while '(< layer PACK_LAYER_FILE_COUNT)
           '(begin (if (eq? (nth PACK_LAYER_FILES layer) 0) 0 (sys__file__close (nth PACK_LAYER_FILES layer)))
                   (set! layer (+ layer 1))))
    (sys__file__close PACK_GLOBAL_FILE)
    (sys__file__close PACK_CONFIG_FILE)))
