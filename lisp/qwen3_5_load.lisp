;; QWEN 3.5 STOOD UP BY ITS OWN PROGRAM — the layout `qwen3_5.py` writes in Python (`_plan`'s collections, `load_weights`
;; with `_head_and_embedding`, `_buffers`, `_tables`, `_bindings`) for the card, written here, read by the boot that
;; `boot "program"` asks for (▶ qwen3_5.py, program_boot.py) after lisp/load_base.lisp, and run as its `(load)` before
;; `qwen3_5.lisp` is read: the 27B (dense), and the 35B's card with its experts on the CPU and a cache_tier of them on the card.
;;
;; ⚖ 2026-12-14 the architect: "the python should leave you the blob of freemem and then a chunk of memory and a couple of
;; lisp function should do the standing up of the engine". The pools are still carved at the boot (until M4), so the
;; collections this program fills are the ones the family's plan asked the boot for: the program works out the same
;; collections from the pack's records — a collection a matrix's name and width, in the names' order — and refuses where
;; its count is not the plan's. The CPU worker's experts and the card's cache_tier of them are the Python boot's still (▶
;; qwen3_5.py `_program_load`): this program runs on the card's worker.
;;
;; What the start binds before this file is read (▶ program_boot.py `start`, qwen3_5.py `program_values`):
;;   the pack        ▶ lisp/load_base.lisp — the config file and the options among it
;;   the shape       CHUNK · RUN RUN_LAYERS
;;   the cache       SINK HOT WARM COLD — the tiers' positions (TIERED)
;;                   DENSE_INTERMEDIATE (a dense layer's, 0 for none) ROWS_MOST (a chunk's rows at the most)
;;   the plan's      PLAN_TYPES — how many collections of matrices the plan has · PLAN_ROWS_SCRATCH PLAN_WINDOW
;;                   PLAN_WINDOW_SCORES PLAN_KRSCRATCH — a prompt's scratch as the plan works it out, which the program
;;                   works out itself and checks (`plan_scratch`) · HANDED_INPUT_ROW
;; What `(load)` reads first from the pack's config (`read_shape`, as qwen3_5.py's `__init__` reads it): HIDDEN Q_HEADS
;;   KV_HEADS HEAD_DIM ROTARY KEY_HEADS VALUE_HEADS LINEAR_HEAD_DIM INTERMEDIATE EPSILON THETA MROPE · EXPERTS PICK_COUNT
;;   (routed experts, 0 for a dense model) · NORM_OFFSET GAINED GAINED_COUNT (▶ load_base.lisp `gained_norms`); and from
;;   the options (`read_options`): MAX_CONTEXT ELEMENT_CACHE_SLICES, SEATS (a card's seats), CARD_TIER_BYTES (the card's
;;   tier, `card_experts_gb`, where CARD_TIER) and LEND_ON (`lend_cache`, on one card).
;;   the settings    ROTATED TIERED ROUTED FUSED EXPERTS_ON_CPU EMBED_ON_CPU EMBED_ROWS_ON_CPU CARD_TIER CARD CPU AHEAD CHAIN
;;                   MIXED SOCKETS COMPOSED PRODUCTS STREAM NOTE_STREAM LAG ROWPOS MROPE — qwen3_5.lisp's, bound as the
;;                   Python boot binds them
;;   the runtime's   STOPS SEEN GENERATE_MOST K_MOST SLOT_ALIGNMENT
;; and what it binds is what qwen3_5.lisp's own header lists, as qwen3_5.py's `_bindings` and `_buffers` bound them.


;; ── what a step reads ────────────────────────────────────────────────────────────────────────────────────────────────
(defun (negated value) (if value #f #t))

;; whether a layer is a DeltaNet layer: it has no attention's query projection
(defun (is_deltanet layer) (negated (record_held layer 'self_attn_q_proj_weight)))

;; whether a name is a routed expert's, which the CPU worker holds (▶ nn_load_bundle.py GATE_UP, DOWN)
(defun (expert_record name)
  (if ROUTED
      (if (sys__string__equal name 'mlp_experts_gate_up_proj) #t (sys__string__equal name 'mlp_experts_down_proj))
      #f))

;; a 256-byte multiple of `bytes` (a cache cache_tier's span in its slot)
(defun (aligned_256 bytes) (* (sys__int__quotient (+ bytes 255) 256) 256))


;; ── ⓪ the config's numbers and the options (NN-327) ─────────────────────────────────────────────────────────────────
;; the model's shape from its config, as qwen3_5.py's `__init__` reads it: a rope's settings under `rope_parameters` or
;; `rope_scaling` where the config has them, its own keys else
(defun (rope_value rope key otherwise)
  (if (eq? rope 0) otherwise (config_value rope key otherwise)))

(defun (read_shape)
  (let ((rope (config_value TEXT_CONFIG 'rope_parameters (config_value TEXT_CONFIG 'rope_scaling 0)))
        (routed (if (sys__dictionary__has TEXT_CONFIG 'num_experts) #t (sys__dictionary__has TEXT_CONFIG 'n_routed_experts))))
    (bind 'HIDDEN (sys__dictionary__get TEXT_CONFIG 'hidden_size))
    (bind 'Q_HEADS (sys__dictionary__get TEXT_CONFIG 'num_attention_heads))
    (bind 'KV_HEADS (sys__dictionary__get TEXT_CONFIG 'num_key_value_heads))
    (bind 'HEAD_DIM (sys__dictionary__get TEXT_CONFIG 'head_dim))
    ;; the rotary's share of a head, rounded down as Python's `int`
    (bind 'ROTARY (sys__int__of_number
                    (sys__float__multiply (sys__float__of_number HEAD_DIM)
                                          (sys__float__of_number (rope_value rope 'partial_rotary_factor (config_value TEXT_CONFIG 'partial_rotary_factor 1.0))))))
    (bind 'KEY_HEADS (config_value TEXT_CONFIG 'linear_num_key_heads 0))
    (bind 'VALUE_HEADS (config_value TEXT_CONFIG 'linear_num_value_heads 0))
    (bind 'LINEAR_HEAD_DIM (config_value TEXT_CONFIG 'linear_key_head_dim 0))
    (bind 'INTERMEDIATE (sys__dictionary__get TEXT_CONFIG (if routed 'moe_intermediate_size 'intermediate_size)))
    (bind 'EPSILON (sys__float__of_number (sys__dictionary__get TEXT_CONFIG 'rms_norm_eps)))
    (bind 'THETA (sys__int__of_number (rope_value rope 'rope_theta (config_value TEXT_CONFIG 'rope_theta 0))))
    (bind 'EXPERTS (if routed (config_value TEXT_CONFIG 'num_experts (sys__dictionary__get TEXT_CONFIG 'n_routed_experts)) 0))
    (bind 'PICK_COUNT (if routed (sys__dictionary__get TEXT_CONFIG 'num_experts_per_tok) 0))
    ;; M-RoPE's row and column sections, interleaved (▶ nn's `rope_angles_mrope_rows`): the row's in the low half, the
    ;; column's above it; 0 where the model has none
    (bind 'MROPE (if (if (if (eq? rope 0) #f (sys__dictionary__has rope 'mrope_section)) (rope_value rope 'mrope_interleaved #f) #f)
                     (let ((section (sys__dictionary__get rope 'mrope_section)))
                       (+ (nth section 1) (* (nth section 2) 65536)))
                     0))
    (gained_norms)))

;; the options this family reads past load_base.lisp's: SEATS, CARD_TIER_BYTES — `card_experts_gb` GiB where the card has
;; a tier of experts — and LEND_ON, the cache lent to the tier on one card
(defun (read_family_options)
  (begin
    (bind 'SEATS (sys__dictionary__get OPTIONS 'seats))
    (bind 'CARD_TIER_BYTES (if CARD_TIER
                               (sys__int__of_number (sys__float__multiply (sys__float__of_number
                                                                            (sys__dictionary__get OPTIONS 'card_experts_gb))
                                                                          1073741824.0))
                               0))
    (bind 'LEND_ON (if (sys__dictionary__get OPTIONS 'lend_cache) (eq? (sys__dictionary__get OPTIONS 'cards) 1) #f))))


;; ── ① the collections: a type a matrix's name and width, as `_plan` keys them, in the names' order ─────────────────────
;; TYPE_NAME TYPE_BITS a collection's record's place in PACK_RECORD_NAMES and its width; TYPE_DATA_BYTES TYPE_SCALES_BYTES
;; its slot's two halves, the first layer's that has it; then T_HEAD T_STATE T_KV (and T_TIER, the card's cache_tier) after them
(defun (plan_types)
  (let ((index 0) (types 0) (most (* PACK_RECORD_COUNT 4)))
    (bind 'TYPE_NAME (sys__node_array__make most))
    (bind 'TYPE_BITS (sys__node_array__make most))
    (bind 'TYPE_DATA_BYTES (sys__node_array__make most))
    (bind 'TYPE_SCALES_BYTES (sys__node_array__make most))
    (bind 'FIRST_TYPE (sys__node_array__make PACK_RECORD_COUNT))
    (while '(< index PACK_RECORD_COUNT)
           '(let ((name (nth PACK_RECORD_NAMES index)) (done 0) (more #t))
              (if (expert_record name)
                  0
                  ;; each width the name has across the layers, the least first: the least above the last one taken
                  (while '(if more #t #f)
                         '(let ((least 0) (first 0) (layer_place 0))
                            (while '(< layer_place RUN)
                                   '(let ((layer (nth RUN_LAYERS layer_place)))
                                      (if (record_held layer name)
                                          (let ((width (nth (record layer name) 4)))
                                            (if (< done width)
                                                (if (if (eq? least 0) #t (< width least))
                                                    (begin (set! least width) (set! first layer))
                                                    0)
                                                0))
                                          0)
                                      (set! layer_place (+ layer_place 1))))
                            (if (eq? least 0)
                                (set! more #f)
                                (let ((fields (record first name)))
                                  (if (eq? done 0) (sys__node_array__set FIRST_TYPE index types) 0)
                                  (sys__node_array__set TYPE_NAME types index)
                                  (sys__node_array__set TYPE_BITS types least)
                                  (sys__node_array__set TYPE_DATA_BYTES types (nth fields 1))
                                  (sys__node_array__set TYPE_SCALES_BYTES types (nth fields 3))
                                  (set! types (+ types 1))
                                  (set! done least))))))
              (set! index (+ index 1))))
    (bind 'TYPES types)
    (if (eq? types PLAN_TYPES)
        0
        (expect (sys__error__refuse (sys__string__concatenate 'the_pack_makes_ types '_collections_of_matrices_and_the_plan_ PLAN_TYPES))))
    (bind 'T_HEAD types)
    (bind 'T_STATE (+ types 1))
    (bind 'T_KV (+ types 2))
    (bind 'T_TIER (+ types 3))))

;; the collection a record of the name at `index` in PACK_RECORD_NAMES is in at `width`: its name's collections lie together,
;; the least width first, from FIRST_TYPE's (▶ `plan_types`) — so a layer's load looks no name up
(defun (type_at index width)
  (let ((type (nth FIRST_TYPE index)))
    (while '(if (< type TYPES) (if (eq? (nth TYPE_BITS type) width) #f #t) #f)
           '(set! type (+ type 1)))
    type))

;; the collection a layer's record of `name` is in
(defun (type_of name width) (type_at (record_index name) width))

;; a view of a layer's record of `name` in its slot: its codes ('data) or its scales ('scales), as `record_plane` names them
(defun (record_plane layer name half)
  (let ((type (type_of name (nth (record layer name) 4))))
    (if (eq? half 'data)
        (nn__element_cache__view layer type 0 0 (nth TYPE_DATA_BYTES type))
        (nn__element_cache__view layer type 0 (aligned (nth TYPE_DATA_BYTES type)) (nth TYPE_SCALES_BYTES type)))))

;; a record's width, by its layer and its name
(defun (width_of layer name) (nth (record layer name) 4))


;; ── the states: a DeltaNet layer's recurrent state and its window, an attention layer's cache in tiers ────────────────
;; STATE_UP_BYTES STATE_DOWN_BYTES the DeltaNet's slot's halves; KV_SLOT_BYTES the cache's halves, and KV_TIER_AT
;; KV_TIER_BYTES each cache_tier's place in a half: sink hot warm_codes warm_scales cold_codes cold_scales (▶ `_plan`)
(defun (plan_states)
  (let ((width (* KV_HEADS HEAD_DIM)) (row8 (* (sys__int__quotient (+ HEAD_DIM 1) 2) 2))
        (row4 (* (sys__int__quotient (+ HEAD_DIM 3) 4) 2)) (cold (if (< 0 COLD) COLD 1)))
    (bind 'CONV_CHANNELS (+ (* (* KEY_HEADS LINEAR_HEAD_DIM) 2) (* VALUE_HEADS LINEAR_HEAD_DIM)))
    (bind 'STATE_UP_BYTES (* (* (* VALUE_HEADS LINEAR_HEAD_DIM) LINEAR_HEAD_DIM) 4))
    (bind 'STATE_DOWN_BYTES (* (* CONV_CHANNELS 3) 2))
    (if (eq? STATE_UP_BYTES 0) (begin (set! STATE_UP_BYTES 256) (set! STATE_DOWN_BYTES 256)) 0)
    (bind 'KV_TIER_AT (sys__node_array__make 6))
    (bind 'KV_TIER_BYTES (sys__node_array__make 6))
    (if TIERED
        (let ((at (* (+ SINK HOT) (* width 2))) (part 2)
              (sizes (sys__node_array__of (* (* WARM KV_HEADS) row8) (* (* WARM KV_HEADS) 2)
                                          (* (* cold KV_HEADS) row4) (* (* cold KV_HEADS) 2))))
          (sys__node_array__set KV_TIER_AT 0 0)
          (sys__node_array__set KV_TIER_BYTES 0 (* SINK (* width 2)))
          (sys__node_array__set KV_TIER_AT 1 (* SINK (* width 2)))
          (sys__node_array__set KV_TIER_BYTES 1 (* HOT (* width 2)))
          (while '(< part 6)
                 '(let ((bytes (nth sizes (- part 2))))
                    (sys__node_array__set KV_TIER_AT part at)
                    (sys__node_array__set KV_TIER_BYTES part bytes)
                    (set! at (+ at (aligned_256 bytes)))
                    (set! part (+ part 1))))
          (bind 'KV_SLOT_BYTES at))
        (bind 'KV_SLOT_BYTES (* (* MAX_CONTEXT width) 2)))))

;; ── the collections, worked out by the program (⚖ 2026-12-24) ────────────────────────────────────────────────────────
;; how many of the layers this machine runs hold a record of `name` at `width`
(defun (layers_holding name width)
  (let ((layer_place 0) (count 0))
    (while '(< layer_place RUN)
           '(let ((layer (nth RUN_LAYERS layer_place)))
              (if (record_held layer name) (if (eq? (width_of layer name) width) (set! count (+ count 1)) 0) 0)
              (set! layer_place (+ layer_place 1))))
    count))

;; how many of them are DeltaNet layers
(defun (deltanet_layers)
  (let ((layer_place 0) (count 0))
    (while '(< layer_place RUN)
           '(begin (if (is_deltanet (nth RUN_LAYERS layer_place)) (set! count (+ count 1)) 0)
                   (set! layer_place (+ layer_place 1))))
    count))

;; an expert's half of the experts' record of `name` — its rows' codes, then a scale a row: the start binds the experts'
;; shape as `experts__<name>`, (rows row_bytes) of every expert's rows (▶ program_boot.py `start`), since their records,
;; one an expert, are the CPU worker's
(defun (expert_half name)
  (let ((shape (sys__string__to_verb (sys__string__concatenate 'experts__ name))))
    (let ((rows (sys__int__quotient (nth shape 0) EXPERTS)))
      (+ (* rows (nth shape 1)) (* rows 2)))))

;; the card's collections, as `_plan` lays them: a collection a matrix's name and width, each a slot a layer that holds
;; it; the head's; the DeltaNet layers' states and the attention layers' caches, a slot a layer and seat; and the card's
;; tier — CARD_TIER_BYTES of whole experts, laid out as the CPU's, the slots the cache may lend it where LEND_ON
;; (each attention layer's warm keys and values, `most` slots a region at the most, two regions a layer)
(defun (plan_collections)
  (let ((collections (sys__node_array__make (if CARD_TIER (+ TYPES 4) (+ TYPES 3)))) (type 0) (deltanet (deltanet_layers))
        (head (global_record 'lm_head_weight)))
    (while '(< type TYPES)
           '(begin (sys__node_array__set collections type
                                         (collection (nth TYPE_DATA_BYTES type) (nth TYPE_SCALES_BYTES type)
                                                     (layers_holding (nth PACK_RECORD_NAMES (nth TYPE_NAME type)) (nth TYPE_BITS type))
                                                     0))
                   (set! type (+ type 1))))
    (if (if ROUTED (negated EXPERTS_ON_CPU) #f)
        (expect (sys__error__refuse 'the_program_plans_no_collection_of_experts_on_the_card))
        0)
    (sys__node_array__set collections T_HEAD (collection (nth head 1) (nth head 3) 1 0))
    (sys__node_array__set collections T_STATE (collection STATE_UP_BYTES STATE_DOWN_BYTES
                                                          (* (if (< 0 deltanet) deltanet 1) SEATS) 0))
    (sys__node_array__set collections T_KV (collection KV_SLOT_BYTES KV_SLOT_BYTES (* (- RUN deltanet) SEATS) 0))
    (if CARD_TIER
        (let ((up (expert_half 'mlp_experts_gate_up_proj)) (down (expert_half 'mlp_experts_down_proj)))
          (let ((slots (sys__int__quotient CARD_TIER_BYTES (slot_bytes up down)))
                (most (sys__int__quotient (* WARM (* KV_HEADS (* (sys__int__quotient (+ HEAD_DIM 1) 2) 2))) (slot_bytes up down))))
            (if (< slots RUN)
                (expect (sys__error__refuse (sys__string__concatenate 'the_card_tier_holds_ slots '_experts_fewer_than_one_a_layer)))
                0)
            (sys__node_array__set collections T_TIER
                                  (collection up down slots (if (if LEND_ON TIERED #f)
                                                                (if (< 0 (- RUN deltanet)) (* (* 2 (- RUN deltanet)) most) 0)
                                                                0)))
            (collections_planned collections (+ TYPES 4))))
        (collections_planned collections (+ TYPES 3)))))

;; ── the buffer classes, worked out by the program (⚖ 2026-12-24; ▶ qwen3_5.py `device_params`) ──────────────────────
;; a prompt's scratch: the rows' — the larger of a chunk's attention and its MLP, 80 KiB a row at least —, the tiered
;; cache's window of fp16 positions and its scores, and the card's tier's rows (`experts_rows`' scratch) — checked against
;; the plan's where the start handed it
(defun (plan_scratch)
  (let ((query_width (* Q_HEADS HEAD_DIM)) (key_width (* KV_HEADS HEAD_DIM)) (picks (* CHUNK PICK_COUNT)))
    (bind 'ROWS_SCRATCH (larger (* CHUNK 81920)
                                (+ (* 16 ROWS_MOST)
                                   (* (* CHUNK 2) (+ (* 3 HIDDEN) (larger (+ (* 8 query_width) (* 2 key_width))
                                                                          (* 4 (larger INTERMEDIATE DENSE_INTERMEDIATE))))))))
    (bind 'WINDOW (if TIERED (* (+ SINK HOT) (* key_width 2)) 0))
    (bind 'WINDOW_SCORES (if TIERED (* (* CHUNK Q_HEADS) (* (+ SINK HOT) 4)) 0))
    (bind 'KRSCRATCH (if CARD_TIER
                         (+ (+ (* (* 2 CHUNK) HIDDEN) (* 18 picks)) (+ (* (* 8 picks) INTERMEDIATE) (+ (* (* 4 picks) HIDDEN) 4096)))
                         0))
    (if (sys__closure_bindings__has 0 'PLAN_ROWS_SCRATCH)
        (if (if (eq? ROWS_SCRATCH PLAN_ROWS_SCRATCH)
                (if (eq? WINDOW PLAN_WINDOW) (if (eq? WINDOW_SCORES PLAN_WINDOW_SCORES) (eq? KRSCRATCH PLAN_KRSCRATCH) #f) #f)
                #f)
            0
            (expect (sys__error__refuse 'the_program_works_out_another_scratch_than_the_plan)))
        0)))

;; nn's classes, as `device_params` sizes them: the card's — a residual's (8 of 2 MiB), the main (4 of a chunk's rows, 4 MiB at
;; least), the attention's outputs (64 of 1 MiB), the largest — the vocabulary's logits, the scores over the context (over
;; the whole of it a chunk at a time where the cache is not tiered), a prompt's scratch: 6 of it, 2 more with the card's
;; tier — and the partials (8 of 1 MiB); the RAM's — a result's and the experts' small, and the embedding's table
(defun (plan_classes)
  (let ((table (class_table)) (head (global_record 'lm_head_weight))
        (embedding (global_record 'model_language_model_embed_tokens_weight)))
    (plan_scratch)
    (class_sized table nn__buffer__class__resid 2097152 8)
    (class_sized table nn__buffer__class__main (larger 4194304 (* (* CHUNK HIDDEN) 2)) 4)
    (class_sized table nn__buffer__class__attn_out 1048576 64)
    (class_sized table nn__buffer__class__logits
                 (larger (larger (larger 8388608 (* (* Q_HEADS MAX_CONTEXT) 4)) (larger (* (nth head 5) 2) ROWS_SCRATCH))
                         (larger (larger WINDOW WINDOW_SCORES)
                                 (larger (if TIERED 0 (* (* CHUNK Q_HEADS) (* MAX_CONTEXT 4))) KRSCRATCH)))
                 (if CARD_TIER 8 6))
    (class_sized table nn__buffer__class__partials 1048576 8)
    (class_sized table nn__buffer__class__result 64 1)
    (class_sized table nn__buffer__class__experts 64 1)
    (class_sized table nn__buffer__class__table (aligned_256 (+ (nth embedding 1) (nth embedding 3))) 1)
    (classes_planned table)))

;; a layer's state, its up or down half
(defun (state_view layer half)
  (if (is_deltanet layer)
      (if (eq? half 'up)
          (nn__element_cache__view layer T_STATE 0 0 STATE_UP_BYTES)
          (nn__element_cache__view layer T_STATE 0 (aligned STATE_UP_BYTES) STATE_DOWN_BYTES))
      (if (eq? half 'up)
          (nn__element_cache__view layer T_KV 0 0 KV_SLOT_BYTES)
          (nn__element_cache__view layer T_KV 0 (aligned KV_SLOT_BYTES) KV_SLOT_BYTES))))

;; a cache_tier of an attention layer's cache, keys (`up`) or values (`down`): its place `part` (▶ `plan_states`)
(defun (cache_tier layer part half)
  (nn__element_cache__view layer T_KV 0 (+ (if (eq? half 'up) 0 (aligned KV_SLOT_BYTES)) (nth KV_TIER_AT part))
                           (nth KV_TIER_BYTES part)))


;; ── ② the weights: the head into its slot, the embedding into its RAM table, then each layer's records and state ─────
(defun (load_head_and_embedding)
  (let ((head (global_record 'lm_head_weight)) (table (global_record 'model_language_model_embed_tokens_weight)))
    (element_row 0 T_HEAD 1)
    (bind 'HEAD_SLOT (load_slot 0 T_HEAD 0 PACK_GLOBAL_FILE head (aligned (nth head 1))))
    (bind 'VOCAB (nth head 5))
    (bind 'HEAD_BITS (nth head 4))
    (bind 'HEAD_CODES (nn__element_cache__view 0 T_HEAD 0 0 (nth head 1)))
    (bind 'HEAD_SCALES (nn__element_cache__view 0 T_HEAD 0 (aligned (nth head 1)) (nth head 3)))
    ;; the embedding stays in RAM, a table the card reads a row of in place: its codes, then a scale a row
    (bind 'TABLE_BYTES (aligned_256 (+ (nth table 1) (nth table 3))))
    (bind 'EMBEDDING_planes (nn__buffer__getnew_ram TABLE_BYTES))
    (expect (nn__buffer__read_file (nn__vector__view EMBEDDING_planes 0 (sys__int__quotient (nth table 1) 2))
                                   PACK_GLOBAL_FILE (nth table 0)))
    (expect (nn__buffer__read_file (nn__vector__view EMBEDDING_planes (sys__int__quotient (nth table 1) 2)
                                                     (sys__int__quotient (nth table 3) 2))
                                   PACK_GLOBAL_FILE (nth table 2)))
    (bind 'EMB_HALVES (sys__int__quotient (nth table 7) 2))
    (bind 'EMB_SCALES (sys__int__quotient (nth table 1) 2))
    (bind 'EMB_BITS (nth table 4))
    (bind 'EMBEDDING (if (eq? EMB_BITS 16)
                         (nn__matrix__create_fp16 (nn__vector__view EMBEDDING_planes 0 EMB_SCALES) VOCAB HIDDEN)
                         (nn__matrix__create_turboquant (nn__vector__view EMBEDDING_planes 0 EMB_SCALES)
                                                        (nn__vector__view EMBEDDING_planes EMB_SCALES VOCAB)
                                                        VOCAB HIDDEN (turboquant_datatype EMB_BITS))))))

;; a record of a layer into its slot, its collection's shape checked — the record the name at `index` names
(defun (load_record layer name index)
  (let ((fields (record layer name)))
    (let ((type (type_at index (nth fields 4))))
      (if (if (eq? (nth fields 1) (nth TYPE_DATA_BYTES type)) (eq? (nth fields 3) (nth TYPE_SCALES_BYTES type)) #f)
          (begin (element_row layer type 1)
                 (load_slot layer type 0 (nth PACK_LAYER_FILES layer) fields (aligned (nth TYPE_DATA_BYTES type))))
          (expect (sys__error__refuse (sys__string__concatenate 'layer_ layer '_has_a_record_of_another_shape_than_its_collection)))))))

(defun (load_layers)
  (let ((layer_place 0))
    (bind 'STATE_SLOTS (sys__node_array__make RUN))
    (while '(< layer_place RUN)
           '(let ((layer (nth RUN_LAYERS layer_place)) (index 0))
              (while '(< index PACK_RECORD_COUNT)
                     '(let ((name (nth PACK_RECORD_NAMES index)))
                        (if (record_held layer name) (if (expert_record name) 0 (load_record layer name index)) 0)
                        (set! index (+ index 1))))
              ;; its state: a DeltaNet layer's recurrent state and window, an attention layer's cache — a slot each
              (let ((type (if (is_deltanet layer) T_STATE T_KV)))
                (element_row layer type 1)
                (sys__node_array__set STATE_SLOTS layer_place (empty_slot layer type 0)))
              (set! layer_place (+ layer_place 1))))
    ;; the card's cache_tier, every layer's row of it, empty at the boot
    (if CARD_TIER
        (let ((layer_place 0))
          (while '(< layer_place RUN)
                 '(begin (element_row (nth RUN_LAYERS layer_place) T_TIER EXPERTS)
                         (set! layer_place (+ layer_place 1)))))
        0)
    (if (eq? (nn__element_cache__pending) 0)
        0
        (expect (sys__error__refuse 'slots_were_reserved_and_never_published)))))


;; ── ③ the buffers, in `_buffers`' order ───────────────────────────────────────────────────────────────────────────────
(defun (load_buffers)
  (let ((norm (global_record 'model_language_model_norm_weight)))
    (buffer 'signs 1024)
    (signs_into (nn__vector__view signs 0 512 nn__vector__datatype__fp16) 0)
    (vector 'nn__rotation__signs 512 nn__vector__datatype__fp16)
    (signs_into nn__rotation__signs 0)
    (buffer 'ones512 1024)
    (halves_of ones512 512 1.0)
    (buffer 'minus1 64)
    (halves_of minus1 32 -1.0)
    (buffer 'one 64)
    (halves_of one 32 1.0)
    (vector 'signs_row HIDDEN nn__vector__datatype__fp16)
    (signs_across signs_row HIDDEN)
    ;; the final norm's weight; its gain, the offset plus the weight, once the buffers stand (▶ `apply_gains`)
    (vector 'fnw HIDDEN nn__vector__datatype__fp16)
    (expect (nn__buffer__read_file fnw PACK_GLOBAL_FILE (nth norm 0)))
    (vector 'x HIDDEN nn__vector__datatype__fp16)
    (vector 'h HIDDEN nn__vector__datatype__fp16)
    (vector 'h1 HIDDEN nn__vector__datatype__fp16)
    (vector 'routed HIDDEN nn__vector__datatype__fp16)
    (vector 'zero_h HIDDEN nn__vector__datatype__fp16)
    (expect (nn__vector__fill zero_h 0.0))
    (buffer 'cs (* ROTARY 4))
    (buffer 'scores (* (* Q_HEADS MAX_CONTEXT) 4))
    (if TIERED
        (buffer 'tier_scratch (+ (* 4 (* (* 4 Q_HEADS) (+ HEAD_DIM 2)))
                                 (* 2 (+ (* (* 2 Q_HEADS) HEAD_DIM) (* (* 3 KV_HEADS) HEAD_DIM)))))
        0)
    (buffer 'mix_scratch 262144)
    (bind 'PROMPT (sys__node_array__make CHUNK))
    (answer_buffers VOCAB)
    ;; a prompt's rows: the scratch, the angles, the tiered cache's window or the one cache's scores, the rows, their h1s
    (buffer 'pf_scratch ROWS_SCRATCH)
    (buffer 'cs_rows (* (* CHUNK ROTARY) 4))
    (if TIERED
        (begin (buffer 'win_k WINDOW)
               (buffer 'win_v WINDOW)
               (buffer 'rows_res (* (* (* 3 CHUNK) (* 4 Q_HEADS)) (+ HEAD_DIM 2)))
               (buffer 'window_scores WINDOW_SCORES))
        (buffer 'scores_rows (* (* (* CHUNK Q_HEADS) MAX_CONTEXT) 4)))
    (vector 'xs (* CHUNK HIDDEN) nn__vector__datatype__fp16)
    (buffer 'h1s (* (* CHUNK HIDDEN) 2))
    (buffer 'rowpos (* CHUNK 12))
    (if ROUTED
        (begin (buffer 'handed_input (* 2 (+ (+ HIDDEN 16) INTERMEDIATE)))
               (bind 'picks (sys__node_array__make PICK_COUNT))
               (buffer 'exp_scratch 131072))
        0)
    (if EXPERTS_ON_CPU
        (begin (buffer 'handed_inputs (* CHUNK HANDED_INPUT_ROW))
               (vector 'rrows (* CHUNK HIDDEN) nn__vector__datatype__fp16)
               (bind 'nrows (sys__node_array__make 1)))
        0)
    (if CARD_TIER
        (begin (vector 'routed_k HIDDEN nn__vector__datatype__fp16)
               (buffer 'kscratch (* 2 (+ (* (* PICK_COUNT 2) INTERMEDIATE) (* (* 2 PICK_COUNT) INTERMEDIATE))))
               (vector 'rrows_k (* CHUNK HIDDEN) nn__vector__datatype__fp16)
               (buffer 'krscratch KRSCRATCH))
        0)))


;; ⭐ THE NORMS' GAIN CONVENTION (▶ nn_load_bundle.py `load_dense`, `Bundle.gain_offset`): where the model's norm is
;;   `(1 + w)·x` (NORM_OFFSET 1) every norm GAINED names — and the final norm, `fnw` — holds one plus its weight, added in
;;   floats and rounded once to a half, as the Python boot writes it. Done once the buffers stand, over a row of `xs` (the
;;   prompt's rows, scratch until a prompt) filled with ones and zeroed after, so no buffer is taken that the Python boot
;;   does not take.
(defun (gain_into plane halves ones)
  (expect (nn__vector__add_float (nn__vector__view plane 0 halves nn__vector__datatype__fp16)
                                          (nn__vector__view ones 0 halves nn__vector__datatype__fp16)
                                          (nn__vector__view plane 0 halves nn__vector__datatype__fp16))))

(defun (apply_gains)
  (if (eq? NORM_OFFSET 0)
      0
      (let ((ones (nn__vector__view xs 0 HIDDEN nn__vector__datatype__fp16)) (layer_place 0))
        (expect (nn__vector__fill ones 1.0))
        (gain_into fnw HIDDEN ones)
        (while '(< layer_place RUN)
               '(let ((layer (nth RUN_LAYERS layer_place)) (index 0))
                  (while '(< index GAINED_COUNT)
                         '(let ((name (nth GAINED index)))
                            (if (record_held layer name)
                                (gain_into (record_plane layer name 'data)
                                           (sys__int__quotient (nth (record layer name) 1) 2) ones)
                                0)
                            (set! index (+ index 1))))
                  (set! layer_place (+ layer_place 1))))
        (expect (nn__vector__fill ones 0.0)))))


;; ── the autotune's matrices (M5, ▶ lisp/autotune.lisp) ──────────────────────────────────────────────────────────────
;; whether the model runs wholly on the card (▶ lisp/autotune.lisp `autotune_defaults`): a card's worker, and nothing the
;; CPU's — no experts, no embedding, no prompt's rows of it
(defun (autotune_wholly_on_card)
  (if ON_PROCESSOR #f (if EXPERTS_ON_CPU #f (if EMBED_ON_CPU #f (negated EMBED_ROWS_ON_CPU)))))

;; whether a record is one the autotune times: a TurboQuant matrix of 4 or 8 bits the card holds — not a routed expert's,
;; not a vector
(defun (autotune_takes name fields)
  (if (expert_record name) #f
      (if (if (eq? (nth fields 4) 8) #t (eq? (nth fields 4) 4))
          (if (< 1 (nth fields 5)) (< 1 (nth fields 6)) #f)
          #f)))

;; every such matrix of the first layer of each kind this machine runs — a DeltaNet layer and an attention layer — as its
;; slots hold it, `(matrix rows columns)` each; `(matrices count)`
(defun (autotune_matrices)
  (let ((matrices (sys__node_array__make (* 2 PACK_RECORD_COUNT))) (count 0) (layer_place 0) (deltanet_seen #f)
        (attention_seen #f))
    (while '(< layer_place RUN)
           '(let ((layer (nth RUN_LAYERS layer_place)) (index 0))
              (if (if (is_deltanet layer) (negated deltanet_seen) (negated attention_seen))
                  (begin
                    (if (is_deltanet layer) (set! deltanet_seen #t) (set! attention_seen #t))
                    (while '(< index PACK_RECORD_COUNT)
                           '(let ((name (nth PACK_RECORD_NAMES index)))
                              (if (record_held layer name)
                                  (let ((fields (record layer name)))
                                    (if (autotune_takes name fields)
                                        (begin
                                          (sys__node_array__set matrices count
                                            (sys__node_array__of
                                              (nn__matrix__create_turboquant (record_plane layer name 'data)
                                                                             (record_plane layer name 'scales)
                                                                             (nth fields 5) (nth fields 6)
                                                                             (turboquant_datatype (nth fields 4)))
                                              (nth fields 5) (nth fields 6)))
                                          (set! count (+ count 1)))
                                        0))
                                  0)
                              (set! index (+ index 1)))))
                  0)
              (set! layer_place (+ layer_place 1))))
    (sys__node_array__of matrices count)))


;; ── ④ the tables, in `_tables`' order: a layer's mixer_table, a position's and a chunk's, then its MLP or its MoE's ─────────
;; a DeltaNet layer's mixer_table over `scratch` (▶ ai_qwen_3's is_deltanet table): 29 cells
(defun (deltanet_cells layer scratch)
  (sys__node_array__of_list
    '((record_plane layer 'input_layernorm_weight 'data)
      (record_plane layer 'linear_attn_in_proj_qkv_weight 'data) (record_plane layer 'linear_attn_in_proj_qkv_weight 'scales)
      (record_plane layer 'linear_attn_in_proj_z_weight 'data) (record_plane layer 'linear_attn_in_proj_z_weight 'scales)
      (record_plane layer 'linear_attn_in_proj_a_weight 'data) (record_plane layer 'linear_attn_in_proj_a_weight 'scales)
      (record_plane layer 'linear_attn_in_proj_b_weight 'data) (record_plane layer 'linear_attn_in_proj_b_weight 'scales)
      (record_plane layer 'linear_attn_conv1d_weight 'data) (record_plane layer 'linear_attn_A_log 'data)
      (record_plane layer 'linear_attn_dt_bias 'data) (record_plane layer 'linear_attn_norm_weight 'data)
      (record_plane layer 'linear_attn_out_proj_weight 'data) (record_plane layer 'linear_attn_out_proj_weight 'scales)
      (state_view layer 'up) (state_view layer 'down) signs minus1 scratch
      HIDDEN KEY_HEADS VALUE_HEADS LINEAR_HEAD_DIM
      (width_of layer 'linear_attn_in_proj_qkv_weight) (width_of layer 'linear_attn_in_proj_z_weight)
      (width_of layer 'linear_attn_in_proj_a_weight) (width_of layer 'linear_attn_in_proj_b_weight)
      (width_of layer 'linear_attn_out_proj_weight))))

;; an attention layer's mixer_table over one cache (▶ ai_qwen_3's attention table): 26 cells
(defun (attention_cells layer scratch angles scores)
  (sys__node_array__of_list
    '((record_plane layer 'input_layernorm_weight 'data)
      (record_plane layer 'self_attn_q_proj_weight 'data) (record_plane layer 'self_attn_q_proj_weight 'scales)
      (record_plane layer 'self_attn_k_proj_weight 'data) (record_plane layer 'self_attn_k_proj_weight 'scales)
      (record_plane layer 'self_attn_v_proj_weight 'data) (record_plane layer 'self_attn_v_proj_weight 'scales)
      (record_plane layer 'self_attn_o_proj_weight 'data) (record_plane layer 'self_attn_o_proj_weight 'scales)
      (record_plane layer 'self_attn_q_norm_weight 'data) (record_plane layer 'self_attn_k_norm_weight 'data)
      (state_view layer 'up) (state_view layer 'down) angles scores signs scratch
      HIDDEN Q_HEADS KV_HEADS HEAD_DIM ROTARY
      (width_of layer 'self_attn_q_proj_weight) (width_of layer 'self_attn_k_proj_weight)
      (width_of layer 'self_attn_v_proj_weight) (width_of layer 'self_attn_o_proj_weight))))

;; an attention layer's mixer_table over the tiered cache (▶ `_tiered_cells`): the one-cache cells with the sink in the cache's
;; place, then the tiers — 42 cells; with `rows`, a prompt's six more (▶ ai_qwen_3__attention_tiered_rows): 48
(defun (tiered_cells layer rows)
  (let ((one (attention_cells layer mix_scratch cs scores)))
    (if rows
        (sys__node_array__of_list
          '((nth one 0) (nth one 1) (nth one 2) (nth one 3) (nth one 4) (nth one 5) (nth one 6) (nth one 7) (nth one 8)
            (nth one 9) (nth one 10) (cache_tier layer 0 'up) (cache_tier layer 0 'down) (nth one 13) (nth one 14) (nth one 15)
            (nth one 16) (nth one 17) (nth one 18) (nth one 19) (nth one 20) (nth one 21) (nth one 22) (nth one 23)
            (nth one 24) (nth one 25) THETA 0
            (cache_tier layer 1 'up) (cache_tier layer 1 'down) (cache_tier layer 2 'up) (cache_tier layer 3 'up) (cache_tier layer 2 'down)
            (cache_tier layer 3 'down) (cache_tier layer 4 'up) (cache_tier layer 5 'up) (cache_tier layer 4 'down) (cache_tier layer 5 'down)
            tier_scratch SINK HOT WARM pf_scratch cs_rows win_k win_v rows_res window_scores))
        (sys__node_array__of_list
          '((nth one 0) (nth one 1) (nth one 2) (nth one 3) (nth one 4) (nth one 5) (nth one 6) (nth one 7) (nth one 8)
            (nth one 9) (nth one 10) (cache_tier layer 0 'up) (cache_tier layer 0 'down) (nth one 13) (nth one 14) (nth one 15)
            (nth one 16) (nth one 17) (nth one 18) (nth one 19) (nth one 20) (nth one 21) (nth one 22) (nth one 23)
            (nth one 24) (nth one 25) THETA 0
            (cache_tier layer 1 'up) (cache_tier layer 1 'down) (cache_tier layer 2 'up) (cache_tier layer 3 'up) (cache_tier layer 2 'down)
            (cache_tier layer 3 'down) (cache_tier layer 4 'up) (cache_tier layer 5 'up) (cache_tier layer 4 'down) (cache_tier layer 5 'down)
            tier_scratch SINK HOT WARM)))))

;; a dense layer's MLP as nn's table over `scratch` (▶ nn's contracts/objects/mlp_table.cuh): 16 cells
(defun (mlp_cells layer scratch)
  (sys__node_array__of_list
    '((record_plane layer 'post_attention_layernorm_weight 'data)
      (record_plane layer 'mlp_gate_proj_weight 'data) (record_plane layer 'mlp_gate_proj_weight 'scales)
      (record_plane layer 'mlp_up_proj_weight 'data) (record_plane layer 'mlp_up_proj_weight 'scales)
      (record_plane layer 'mlp_down_proj_weight 'data) (record_plane layer 'mlp_down_proj_weight 'scales)
      signs one scratch HIDDEN INTERMEDIATE
      (width_of layer 'mlp_gate_proj_weight) (width_of layer 'mlp_up_proj_weight) (width_of layer 'mlp_down_proj_weight) EPSILON)))

;; a routed layer's router and shared expert (▶ ai_qwen_3's pre table): 17 cells; and the shared expert's down (post): 6
(defun (router_cells layer)
  (sys__node_array__of_list
    '((record_plane layer 'post_attention_layernorm_weight 'data)
      (record_plane layer 'mlp_gate_weight 'data) (record_plane layer 'mlp_gate_weight 'scales)
      (record_plane layer 'mlp_shared_expert_gate_proj_weight 'data) (record_plane layer 'mlp_shared_expert_gate_proj_weight 'scales)
      (record_plane layer 'mlp_shared_expert_up_proj_weight 'data) (record_plane layer 'mlp_shared_expert_up_proj_weight 'scales)
      (record_plane layer 'mlp_shared_expert_gate_weight 'data) (record_plane layer 'mlp_shared_expert_gate_weight 'scales)
      signs pf_scratch HIDDEN INTERMEDIATE EXPERTS PICK_COUNT
      (width_of layer 'mlp_gate_weight) (width_of layer 'mlp_shared_expert_down_proj_weight))))

(defun (shared_down_cells layer)
  (sys__node_array__of_list
    '((record_plane layer 'mlp_shared_expert_down_proj_weight 'data) (record_plane layer 'mlp_shared_expert_down_proj_weight 'scales)
      HIDDEN INTERMEDIATE PICK_COUNT (width_of layer 'mlp_shared_expert_down_proj_weight))))

;; each layer's tables, an array of each indexed by its place in RUN (▶ `_bindings`)
(defun (mixer_table layer)
  (if (is_deltanet layer) (deltanet_cells layer mix_scratch) (tiered_cells layer #f)))
(defun (mixer_rows_table layer)
  (if (is_deltanet layer) (deltanet_cells layer pf_scratch) (tiered_cells layer #t)))
(defun (mlp_table layer) (mlp_cells layer mix_scratch))
(defun (mlp_rows_table layer) (mlp_cells layer pf_scratch))
(defun (layer_number layer) layer)
(defun (none_ahead layer) 0)

(defun (load_tables)
  (begin
    (layer_array 'MIXER 'mixer_table)
    (layer_array 'MIXER_ROWS 'mixer_rows_table)
    (if ROUTED
        (begin (layer_array 'PRE 'router_cells)
               (layer_array 'POST 'shared_down_cells)
               (layer_array 'AHEAD_NEXT 'none_ahead))
        (begin (layer_array 'MLP 'mlp_table)
               (layer_array 'MLP_ROWS 'mlp_rows_table)))))


;; ── ⑤ the names qwen3_5.lisp reads, as `_bindings` binds them ─────────────────────────────────────────────────────────
(defun (load_names)
  (begin
    (bind 'HIDDEN_BYTES (* 2 HIDDEN))
    (layer_array 'DELTANET 'is_deltanet)
    (layer_array 'LAYER 'layer_number)
    (bind 'STATE_TABLE T_STATE)
    (bind 'STATE_UP_AT 0)
    (bind 'STATE_DOWN_AT (aligned STATE_UP_BYTES))
    (bind 'STATE_SLOT 0)
    (if EXPERTS_ON_CPU (bind 'HERE (sys__node_array__make 3)) 0)))


;; ── the load: the steps in `load_weights`' and `load_buffers`' order, the files let go, the first fault answered ──────
(defun (load)
  (begin
    (sys__closure_bindings__add 0 'LOAD_FAULT 0)
    (read_config)
    (read_shape)
    (read_options)
    (read_family_options)
    (plan_classes)
    (make_buffer_classes)
    (plan_types)
    (plan_states)
    (plan_collections)
    (make_element_cache)
    (load_head_and_embedding)
    (load_layers)
    (load_buffers)
    (apply_gains)
    (load_tables)
    (load_names)
    (autotune_defaults)
    (autotune)
    (choose_products)
    (close_pack)
    (if (eq? LOAD_FAULT 0) #t LOAD_FAULT)))
