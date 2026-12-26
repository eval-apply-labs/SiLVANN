;; MINISTRAL 3 STOOD UP BY ITS OWN PROGRAM — the layout `mistral3.py` writes in Python (`_plan`'s geometry,
;; `load_weights`, `_head_and_embedding`, `_buffers`, `_bindings`), written here, read by the boot that `boot "program"`
;; asks for (▶ mistral3.py, program_boot.py) and run as its `(load)`, before `mistral3.lisp` is read.
;;
;; ⚖ 2026-12-14 the architect: "the python should leave you the blob of freemem and then a chunk of memory and a couple of
;; lisp function should do the standing up of the engine". The pools are still carved at the boot (until M4), so the
;; collections this program fills are the ones the family's plan asked the boot for: the program works out the same
;; collections from the pack's records, and refuses where a record does not fit them.
;;
;; What the start binds before this file is read (▶ program_boot.py `start`, mistral3.py `program_values`):
;;   the pack        PACK_LAYER_FILES PACK_LAYER_FILE_COUNT PACK_GLOBAL_FILE — the files, open, a layer's at its number ·
;;                   PACK_RECORD_NAMES PACK_RECORD_COUNT — the run layers' records' names, sorted (a Ministral layer's all) · record__<layer>__<name>, record__global__<name> — a record each:
;;                   (data_at data_bytes scales_at scales_bytes bits rows columns row_bytes)
;;                   PACK_CONFIG_FILE OPTIONS — the config file and the boot's options (▶ lisp/load_base.lisp)
;;   the shape       CHUNK KV_ROWS RUN RUN_LAYERS — the layers this machine runs, a node array
;;                   MLP_ROWS_MOST (the rows nn's MLP scratch starts with the pairs of)
;;   the plan's      PLAN_MLP_SCRATCH PLAN_ATTENTION_SCRATCH PLAN_SCORES_ROWS PLAN_TABLE_BYTES — the scratch's sizes as the
;;                   plan works them out, which the program works out itself and checks (`plan_scratch`)
;;   the rotary      FREQUENCIES — YaRN's, a float each · ROPE_SCALE · QUERY_SPAN QUERY_SCALES — the queries' scale a span
;;                   of positions each (Llama 4's)
;;   the runtime's   STOPS SEEN GENERATE_MOST K_MOST EMBED_ON_CPU CARD CPU SLOT_ALIGNMENT
;; What `(load)` reads first from the pack's config (`read_shape`, as mistral3.py's `__init__` reads it): HIDDEN
;;   INTERMEDIATE EPSILON Q_HEADS KV_HEADS HEAD_DIM Q_WIDTH KV_WIDTH HIDDEN_BYTES, and VOCAB the head's rows; and from the
;;   options (`read_options`): MAX_CONTEXT ELEMENT_CACHE_SLICES.
;; and what it binds is what mistral3.lisp's own header lists, as mistral3.py's `_bindings` and `_buffers` bound them.


;; The shared procedures — `expect`, `bind`, `sys__node_array__make`, `aligned`, `record`, `global_record`, `record_index`,
;; `turboquant_datatype`, `bits_of`, `load_slot`, `vector`, `buffer`, `signs_into`, `answer_buffers`, `layer_array`,
;; `close_pack` — are lisp/load_base.lisp's, read before this file.


;; ── ⓪ the config's numbers (NN-327) ──────────────────────────────────────────────────────────────────────────────────
;; the model's shape from its config, as mistral3.py's `__init__` reads it: a head's width `head_dim`, else the hidden
;; width shared by the query heads; the vocabulary the head's rows
(defun (read_shape)
  (begin
    (bind 'HIDDEN (sys__dictionary__get TEXT_CONFIG 'hidden_size))
    (bind 'INTERMEDIATE (sys__dictionary__get TEXT_CONFIG 'intermediate_size))
    (bind 'EPSILON (sys__float__of_number (sys__dictionary__get TEXT_CONFIG 'rms_norm_eps)))
    (bind 'Q_HEADS (sys__dictionary__get TEXT_CONFIG 'num_attention_heads))
    (bind 'KV_HEADS (sys__dictionary__get TEXT_CONFIG 'num_key_value_heads))
    (bind 'HEAD_DIM (config_value TEXT_CONFIG 'head_dim (sys__int__quotient HIDDEN Q_HEADS)))
    (bind 'Q_WIDTH (* Q_HEADS HEAD_DIM))
    (bind 'KV_WIDTH (* KV_HEADS HEAD_DIM))
    (bind 'HIDDEN_BYTES (* 2 HIDDEN))
    (bind 'VOCAB (nth (global_record 'lm_head_weight) 5))))


;; ── ① the collections: a type a shape of matrix, as `_plan` groups them ────────────────────────────────────────────────
;; RECORD_TYPE and RECORD_PLACE a record's collection and its slot in a layer's; TYPE_DATA_BYTES TYPE_SCALES_BYTES and
;; TYPE_WIDTH a collection's halves and its records a layer; then HEAD_TYPE and KV_TYPE after them
(defun (plan_types)
  (let ((index 0) (types 0) (first (nth RUN_LAYERS 0)))
    (bind 'RECORD_TYPE (sys__node_array__make PACK_RECORD_COUNT))
    (bind 'RECORD_PLACE (sys__node_array__make PACK_RECORD_COUNT))
    (bind 'TYPE_DATA_BYTES (sys__node_array__make PACK_RECORD_COUNT))
    (bind 'TYPE_SCALES_BYTES (sys__node_array__make PACK_RECORD_COUNT))
    (bind 'TYPE_WIDTH (sys__node_array__make PACK_RECORD_COUNT))
    (while '(< index PACK_RECORD_COUNT)
           '(let ((fields (record first (nth PACK_RECORD_NAMES index))) (type 0))
              (while '(if (< type types)
                          (if (eq? (nth TYPE_DATA_BYTES type) (nth fields 1))
                              (if (eq? (nth TYPE_SCALES_BYTES type) (nth fields 3)) #f #t)
                              #t)
                          #f)
                     '(set! type (+ type 1)))
              (if (eq? type types)
                  (begin (sys__node_array__set TYPE_DATA_BYTES type (nth fields 1))
                         (sys__node_array__set TYPE_SCALES_BYTES type (nth fields 3))
                         (sys__node_array__set TYPE_WIDTH type 0)
                         (set! types (+ types 1)))
                  0)
              (sys__node_array__set RECORD_TYPE index type)
              (sys__node_array__set RECORD_PLACE index (nth TYPE_WIDTH type))
              (sys__node_array__set TYPE_WIDTH type (+ (nth TYPE_WIDTH type) 1))
              (set! index (+ index 1))))
    (bind 'TYPES types)
    (bind 'HEAD_TYPE types)
    (bind 'KV_TYPE (+ types 1))))

;; the card's collections, worked out by the program (⚖ 2026-12-24), as `_plan` lays them: a collection a shape, a slot a
;; record of it in each layer; the head's; the cache, a slot a layer — its keys and values each a tq8 matrix of a row a
;; position and key-value head (HEAD_DIM codes and a scale)
(defun (plan_collections)
  (let ((collections (sys__node_array__make (+ TYPES 2))) (type 0) (head (global_record 'lm_head_weight))
        (cache (* KV_ROWS (+ HEAD_DIM 2))))
    (while '(< type TYPES)
           '(begin (sys__node_array__set collections type (collection (nth TYPE_DATA_BYTES type) (nth TYPE_SCALES_BYTES type)
                                                                      (* RUN (nth TYPE_WIDTH type)) 0))
                   (set! type (+ type 1))))
    (sys__node_array__set collections HEAD_TYPE (collection (nth head 1) (nth head 3) 1 0))
    (sys__node_array__set collections KV_TYPE (collection cache cache RUN 0))
    (collections_planned collections (+ TYPES 2))))

;; a view of a record's plane in its slot: its codes ('data) or its scales ('scales), as `plane` names them
(defun (plane layer name half)
  (let ((index (record_index name)))
    (let ((type (nth RECORD_TYPE index)) (place (nth RECORD_PLACE index)))
      (if (eq? half 'data)
          (nn__element_cache__view layer type place 0 (nth TYPE_DATA_BYTES type))
          (nn__element_cache__view layer type place (aligned (nth TYPE_DATA_BYTES type)) (nth TYPE_SCALES_BYTES type))))))


;; ── ② the weights: the head into its slot, the embedding into its RAM table, then each layer's records ──────────────
(defun (load_head_and_embedding)
  (let ((head (global_record 'lm_head_weight)) (table (global_record 'model_language_model_embed_tokens_weight)))
    (element_row 0 HEAD_TYPE 1)
    (load_slot 0 HEAD_TYPE 0 PACK_GLOBAL_FILE head (aligned (nth head 1)))
    (bind 'HEAD_DATA_BYTES (nth head 1))
    (bind 'HEAD_SCALES_BYTES (nth head 3))
    (bind 'HEAD_BITS (nth head 4))
    ;; the embedding stays in RAM, a table the card reads a row of in place: its codes, then a scale a row
    (bind 'EMBEDDING_planes (nn__buffer__getnew_ram TABLE_BYTES))
    (expect (nn__buffer__read_file (nn__vector__view EMBEDDING_planes 0 (sys__int__quotient (nth table 1) 2))
                                   PACK_GLOBAL_FILE (nth table 0)))
    (expect (nn__buffer__read_file (nn__vector__view EMBEDDING_planes (sys__int__quotient (nth table 1) 2)
                                                     (sys__int__quotient (nth table 3) 2))
                                   PACK_GLOBAL_FILE (nth table 2)))
    (bind 'EMBEDDING (nn__matrix__create_turboquant
                       (nn__vector__view EMBEDDING_planes 0 (sys__int__quotient (nth table 1) 2))
                       (nn__vector__view EMBEDDING_planes (sys__int__quotient (nth table 1) 2) VOCAB)
                       VOCAB HIDDEN (turboquant_datatype (nth table 4))))))

(defun (load_layers)
  (let ((layer_place 0))
    (bind 'KV_SLOTS (sys__node_array__make RUN))
    (while '(< layer_place RUN)
           '(let ((layer (nth RUN_LAYERS layer_place)) (index 0))
              ;; the layer's rows: one a collection its records lie in, as wide as the collection's places
              (while '(< index PACK_RECORD_COUNT)
                     '(begin (if (eq? (nth RECORD_PLACE index) 0)
                                 (element_row layer (nth RECORD_TYPE index) (nth TYPE_WIDTH (nth RECORD_TYPE index)))
                                 0)
                             (set! index (+ index 1))))
              (set! index 0)
              (while '(< index PACK_RECORD_COUNT)
                     '(let ((fields (record layer (nth PACK_RECORD_NAMES index))) (type (nth RECORD_TYPE index)))
                        (if (eq? (nth fields 1) (nth TYPE_DATA_BYTES type))
                            (if (eq? (nth fields 3) (nth TYPE_SCALES_BYTES type))
                                (load_slot layer type (nth RECORD_PLACE index) (nth PACK_LAYER_FILES layer) fields
                                           (aligned (nth TYPE_DATA_BYTES type)))
                                (expect (sys__error__refuse (sys__string__concatenate 'layer_ layer '_has_a_record_of_another_shape))))
                            (expect (sys__error__refuse (sys__string__concatenate 'layer_ layer '_has_a_record_of_another_shape))))
                        (set! index (+ index 1))))
              ;; the cache: a slot a layer, its keys in the up half and its values in the down
              (element_row layer KV_TYPE 1)
              (sys__node_array__set KV_SLOTS layer_place (empty_slot layer KV_TYPE 0))
              (set! layer_place (+ layer_place 1))))
    (if (eq? (nn__element_cache__pending) 0)
        0
        (expect (sys__error__refuse 'slots_were_reserved_and_never_published)))))


;; ── ③ the buffers, in `_buffers`' order: the scratch, the constants, the angles' tables, the answer's ─────────────────
(defun (angle_table table scale)                    ; a row a position, its cosines then its sines, `scale` a span each
  (let ((span 0) (spans (sys__int__quotient (+ MAX_CONTEXT (- QUERY_SPAN 1)) QUERY_SPAN)))
    (while '(< span spans)
           '(let ((first (* span QUERY_SPAN)))
              (expect (nn__vector__angle_rows table FREQUENCIES first
                                              (if (< (- MAX_CONTEXT first) QUERY_SPAN) (- MAX_CONTEXT first) QUERY_SPAN)
                                              ROPE_SCALE (if scale (nth QUERY_SCALES span) 1.0)))
              (set! span (+ span 1))))))

(defun (load_buffers)
  (let ((norm (global_record 'model_language_model_norm_weight)))
    (buffer 'signs 1024)
    (signs_into (nn__vector__view signs 0 512 nn__vector__datatype__fp16) 0)
    (vector 'nn__rotation__signs 512 nn__vector__datatype__fp16)
    (signs_into nn__rotation__signs 0)
    (buffer 'ones 1024)
    (expect (nn__vector__fill (nn__vector__view ones 0 512 nn__vector__datatype__fp16) 1.0))
    (vector 'signs_across_hidden HIDDEN nn__vector__datatype__fp16)
    (signs_across signs_across_hidden HIDDEN)
    (vector 'final_norm HIDDEN nn__vector__datatype__fp16)
    (expect (nn__buffer__read_file final_norm PACK_GLOBAL_FILE (nth norm 0)))
    (vector 'zeros HIDDEN nn__vector__datatype__fp16)
    (expect (nn__vector__fill zeros 0.0))
    (buffer 'one 64)
    (expect (nn__vector__fill (nn__vector__view one 0 32 nn__vector__datatype__fp16) 1.0))
    (buffer 'mlp_scratch MLP_SCRATCH)
    (vector 'residual_rows (* CHUNK HIDDEN) nn__vector__datatype__fp16)
    (vector 'residual_attended_rows (* CHUNK HIDDEN) nn__vector__datatype__fp16)
    (buffer 'att_scratch ATTENTION_SCRATCH)
    (buffer 'scores_rows SCORES_ROWS)
    (bind 'PROMPT (sys__node_array__make CHUNK))
    (vector 'residual HIDDEN nn__vector__datatype__fp16)
    (vector 'residual_attended HIDDEN nn__vector__datatype__fp16)
    (vector 'embedding_row HIDDEN nn__vector__datatype__tqfp16)
    (vector 'embedding_hadamard HIDDEN nn__vector__datatype__fp16)
    (vector 'normed HIDDEN nn__vector__datatype__fp16)
    (vector 'normed_rotated HIDDEN nn__vector__datatype__fp16)
    (vector 'projected HIDDEN nn__vector__datatype__fp16)
    (vector 'final_normed HIDDEN nn__vector__datatype__fp16)
    (vector 'final_normed_rotated HIDDEN nn__vector__datatype__fp16)
    (vector 'queries Q_WIDTH nn__vector__datatype__fp16)
    (vector 'keys KV_WIDTH nn__vector__datatype__fp16)
    (vector 'values KV_WIDTH nn__vector__datatype__fp16)
    (vector 'answers Q_WIDTH nn__vector__datatype__fp16)
    (vector 'answers_rotated Q_WIDTH nn__vector__datatype__fp16)
    (vector 'queries_turned Q_WIDTH nn__vector__datatype__tqfp16)
    (vector 'answers_turned Q_WIDTH nn__vector__datatype__tqfp16)
    (vector 'gate INTERMEDIATE nn__vector__datatype__fp16)
    (vector 'up INTERMEDIATE nn__vector__datatype__fp16)
    (vector 'activation_rotated INTERMEDIATE nn__vector__datatype__fp16)
    (buffer 'attention_scores (* (* Q_HEADS MAX_CONTEXT) 4))
    (buffer 'attention_residual (* (* Q_HEADS (+ HEAD_DIM 2)) 4))
    (bind 'keys_by_head (nn__matrix__create_fp16 keys KV_HEADS HEAD_DIM))
    (bind 'values_by_head (nn__matrix__create_fp16 values KV_HEADS HEAD_DIM))
    (bind 'queries_by_head (nn__matrix__create_fp16 queries Q_HEADS HEAD_DIM))
    (bind 'queries_by_head_turned (nn__matrix__create_tqfp16 queries_turned Q_HEADS HEAD_DIM))
    (bind 'answers_by_head_turned (nn__matrix__create_tqfp16 answers_turned Q_HEADS HEAD_DIM))
    (bind 'answers_by_head (nn__matrix__create_fp16 answers Q_HEADS HEAD_DIM))
    ;; every position's cosines then sines, fp32, a row each: the keys', and the queries' with their scale in them
    (buffer 'KEY_ANGLES (* (* MAX_CONTEXT HEAD_DIM) 4))
    (buffer 'QUERY_ANGLES (* (* MAX_CONTEXT HEAD_DIM) 4))
    (angle_table KEY_ANGLES #f)
    (angle_table QUERY_ANGLES #t)
    (answer_buffers VOCAB)))


;; ── ④ the names mistral3.lisp is written against, as `_bindings` binds them ──────────────────────────────────────────
(defun (input_norm layer) (nn__vector__view (plane layer 'input_layernorm_weight 'data) 0 HIDDEN nn__vector__datatype__fp16))
(defun (post_norm layer) (nn__vector__view (plane layer 'post_attention_layernorm_weight 'data) 0 HIDDEN nn__vector__datatype__fp16))
(defun (q_codes layer) (plane layer 'self_attn_q_proj_weight 'data))
(defun (q_scales layer) (plane layer 'self_attn_q_proj_weight 'scales))
(defun (k_codes layer) (plane layer 'self_attn_k_proj_weight 'data))
(defun (k_scales layer) (plane layer 'self_attn_k_proj_weight 'scales))
(defun (v_codes layer) (plane layer 'self_attn_v_proj_weight 'data))
(defun (v_scales layer) (plane layer 'self_attn_v_proj_weight 'scales))
(defun (o_codes layer) (plane layer 'self_attn_o_proj_weight 'data))
(defun (o_scales layer) (plane layer 'self_attn_o_proj_weight 'scales))
(defun (gate_codes layer) (plane layer 'mlp_gate_proj_weight 'data))
(defun (gate_scales layer) (plane layer 'mlp_gate_proj_weight 'scales))
(defun (up_codes layer) (plane layer 'mlp_up_proj_weight 'data))
(defun (up_scales layer) (plane layer 'mlp_up_proj_weight 'scales))
(defun (down_codes layer) (plane layer 'mlp_down_proj_weight 'data))
(defun (down_scales layer) (plane layer 'mlp_down_proj_weight 'scales))

;; a layer's MLP as nn's table (▶ nn's contracts/objects/mlp.cuh): its 16 cells in one call, each evaluated here
(defun (mlp_table layer)
  (sys__node_array__of_list '((plane layer 'post_attention_layernorm_weight 'data)
                              (gate_codes layer) (gate_scales layer) (up_codes layer) (up_scales layer)
                              (down_codes layer) (down_scales layer)
                              signs one mlp_scratch HIDDEN INTERMEDIATE GATE_BITS UP_BITS DOWN_BITS EPSILON)))

;; the cache's tq8 rows of a layer: their codes from `at`, and their rows' scales after the codes
(defun (cache_rows layer at)
  (nn__element_cache__view layer KV_TYPE 0 at (* KV_ROWS HEAD_DIM)))
(defun (cache_row_scales layer at)
  (nn__element_cache__view layer KV_TYPE 0 (+ at (* KV_ROWS HEAD_DIM)) (* KV_ROWS 2)))

;; a layer's attention as nn's table (▶ nn's contracts/objects/attention.cuh), where a prompt runs as rows: its 28 cells
;; in one call
(defun (attention_table layer)
  (sys__node_array__of_list '((plane layer 'input_layernorm_weight 'data)
                              (q_codes layer) (q_scales layer) (k_codes layer) (k_scales layer)
                              (v_codes layer) (v_scales layer) (o_codes layer) (o_scales layer)
                              (cache_rows layer KEYS_AT) (cache_rows layer VALUES_AT) QUERY_ANGLES
                              KEY_ANGLES signs att_scratch scores_rows
                              (cache_row_scales layer KEYS_AT) (cache_row_scales layer VALUES_AT)
                              HIDDEN Q_HEADS KV_HEADS HEAD_DIM Q_BITS K_BITS V_BITS O_BITS 8 EPSILON)))

(defun (load_names)
  (begin
    (bind 'HEAD_CODES (nn__element_cache__view 0 HEAD_TYPE 0 0 HEAD_DATA_BYTES))
    (bind 'HEAD_SCALES (nn__element_cache__view 0 HEAD_TYPE 0 (aligned HEAD_DATA_BYTES) HEAD_SCALES_BYTES))
    (bind 'KEYS_AT 0)
    (bind 'VALUES_AT (aligned (* KV_ROWS (+ HEAD_DIM 2))))
    (bind 'KV_SCALES_AT (* KV_ROWS HEAD_DIM))
    (bind 'ANGLES_ROW_HALVES (* HEAD_DIM 2))
    (bind 'Q_BITS (bits_of 'self_attn_q_proj_weight))
    (bind 'K_BITS (bits_of 'self_attn_k_proj_weight))
    (bind 'V_BITS (bits_of 'self_attn_v_proj_weight))
    (bind 'O_BITS (bits_of 'self_attn_o_proj_weight))
    (bind 'GATE_BITS (bits_of 'mlp_gate_proj_weight))
    (bind 'UP_BITS (bits_of 'mlp_up_proj_weight))
    (bind 'DOWN_BITS (bits_of 'mlp_down_proj_weight))
    (bind 'MLP_WORDS (if (eq? GATE_BITS 16) #t (if (eq? UP_BITS 16) #t (eq? DOWN_BITS 16))))
    (bind 'LAYER RUN_LAYERS)
    (layer_array 'INPUT_NORM 'input_norm)
    (layer_array 'POST_NORM 'post_norm)
    (layer_array 'Q_CODES 'q_codes) (layer_array 'Q_SCALES 'q_scales)
    (layer_array 'K_CODES 'k_codes) (layer_array 'K_SCALES 'k_scales)
    (layer_array 'V_CODES 'v_codes) (layer_array 'V_SCALES 'v_scales)
    (layer_array 'O_CODES 'o_codes) (layer_array 'O_SCALES 'o_scales)
    (layer_array 'GATE_CODES 'gate_codes) (layer_array 'GATE_SCALES 'gate_scales)
    (layer_array 'UP_CODES 'up_codes) (layer_array 'UP_SCALES 'up_scales)
    (layer_array 'DOWN_CODES 'down_codes) (layer_array 'DOWN_SCALES 'down_scales)
    (layer_array 'MLP 'mlp_table)
    ;; a prompt as rows where every matrix is TurboQuant's and the widths are whole blocks of 512
    (bind 'ROWS (if (eq? (sys__int__remainder HIDDEN 512) 0)
                    (if (eq? (sys__int__remainder Q_WIDTH 512) 0)
                        (if (eq? Q_BITS 16) #f (if (eq? K_BITS 16) #f (if (eq? V_BITS 16) #f
                          (if (eq? O_BITS 16) #f (if MLP_WORDS #f #t)))))
                        #f)
                    #f))
    (if ROWS (layer_array 'ATTENTION 'attention_table) 0)))


;; ── the load: the steps in `load_weights`' and `load_buffers`' order, the files let go, the first fault answered ──────
;; ── the buffer classes, worked out by the program (⚖ 2026-12-24; ▶ mistral3.py `device_params`) ──────────────────────
;; a prompt's scratch: the MLP's (a position's, or a chunk's rows after nn's pairs), the attention's (its rows' pairs, then
;; their halves, and over the tq8 cache the chunk's values, its queries, keys and values turned, its answers turned and two
;; residuals a row and query head), a chunk's scores over the context (32 MiB at least), and the embedding's table in RAM
;; (its codes, then a scale a row) — checked against the plan's where the start handed it
(defun (plan_scratch)
  (let ((rows (* 2 CHUNK)) (table (global_record 'model_language_model_embed_tokens_weight)))
    (bind 'MLP_SCRATCH (larger (* 2 (+ (* 2 HIDDEN) (* 4 INTERMEDIATE)))
                               (+ (* 8 MLP_ROWS_MOST) (* rows (+ (* 3 HIDDEN) (* 4 INTERMEDIATE))))))
    (bind 'ATTENTION_SCRATCH (+ (+ 4096 (* rows (+ (* 3 HIDDEN) (+ (* 3 Q_WIDTH) KV_WIDTH))))
                                (+ (* rows (+ (* 3 KV_WIDTH) (* 2 Q_WIDTH))) (* (* 8 CHUNK) (* Q_HEADS (+ HEAD_DIM 2))))))
    (bind 'SCORES_ROWS (larger (* (* Q_HEADS MAX_CONTEXT) 4) 33554432))
    (bind 'TABLE_BYTES (* (sys__int__quotient (+ (+ (nth table 1) (nth table 3)) 255) 256) 256))
    (if (sys__closure_bindings__has 0 'PLAN_MLP_SCRATCH)
        (if (if (eq? MLP_SCRATCH PLAN_MLP_SCRATCH)
                (if (eq? ATTENTION_SCRATCH PLAN_ATTENTION_SCRATCH)
                    (if (eq? SCORES_ROWS PLAN_SCORES_ROWS) (eq? TABLE_BYTES PLAN_TABLE_BYTES) #f)
                    #f)
                #f)
            0
            (expect (sys__error__refuse 'the_program_works_out_another_scratch_than_the_plan)))
        0)))

;; nn's classes, as `device_params` sizes them: the card's — a residual's (8 of 2 MiB), the main (4 of 4 MiB), the
;; attention's outputs (64 of 1 MiB), the largest (7: the vocabulary's logits, the scores over the context, a prompt's
;; scratch) and the partials (8 of 1 MiB); the RAM's — a result's and the experts' small, and the embedding's table
(defun (plan_classes)
  (let ((table (class_table)))
    (plan_scratch)
    (class_sized table nn__buffer__class__resid 2097152 8)
    (class_sized table nn__buffer__class__main 4194304 4)
    (class_sized table nn__buffer__class__attn_out 1048576 64)
    (class_sized table nn__buffer__class__logits
                 (larger (larger (larger 8388608 (* (* Q_HEADS MAX_CONTEXT) 4)) (larger (* VOCAB 2) MLP_SCRATCH))
                         (larger ATTENTION_SCRATCH SCORES_ROWS))
                 7)
    (class_sized table nn__buffer__class__partials 1048576 8)
    (class_sized table nn__buffer__class__result 64 1)
    (class_sized table nn__buffer__class__experts 64 1)
    (class_sized table nn__buffer__class__table TABLE_BYTES 1)
    (classes_planned table)))

(defun (load)
  (begin
    (sys__closure_bindings__add 0 'LOAD_FAULT 0)
    (read_config)
    (read_shape)
    (read_options)
    (plan_classes)
    (make_buffer_classes)
    (plan_types)
    (plan_collections)
    (make_element_cache)
    (load_head_and_embedding)
    (load_layers)
    (load_buffers)
    (load_names)
    (close_pack)
    (if (eq? LOAD_FAULT 0) #t LOAD_FAULT)))
