;; ══ nn's OWN DEFUNS AND BASE LISTS — THE INIT'S ══════════════════════════════════════════════════════════════════
;; ⚖ 2026-12-06 "defuns of the package live in their init method... and so do the cons of their base lists". nn's init
;; is C today and holds no Lisp yet, so a program loads these, and the loader binds the two base lists they read:
;;   nn__element_cache__types   the pack's cache element types by name, in its type table's order — a name's place is
;;                              its type's number
;;   nn__rotation__signs        the pack's rotation signs, an fp16 vector of at least 512 (the tqfp16 conversions read it)

;; ⚖ 2026-12-06 "ok nn__element_cache__type is the enum btw, so it would be (nn__element_cache__reserve
;; (nn__element_cache__type_value 'type)) and the enum could be as simple as being a list of values": a cache element
;; type's number, the one the element cache's verbs take, from the name a program writes. A name the list does not hold
;; is refused (OPCL).
(defun (nn__element_cache__type_value type)
  (sys__list__position nn__element_cache__types type))

;; ⚖ 2026-12-06 "for your point 2 i think it works, let's do the function in the init defun": a matrix straight from a
;; slot of the element cache — its values from `offset`, and a TurboQuant matrix's row scales right after them, as the
;; loader's slot plan lays them; an fp16 matrix has no scales.
(defun (nn__element_cache__matrix layer type element offset rows columns datatype)
  (let ((values_bytes (nn__matrix__data_bytes rows columns datatype)))
    (if (eq? datatype nn__matrix__datatype__fp16)
        (nn__matrix__create_fp16 (nn__element_cache__view layer type element offset values_bytes) rows columns)
        (nn__matrix__create_turboquant (nn__element_cache__view layer type element offset values_bytes)
                                        (nn__element_cache__view layer type element (+ offset values_bytes) (* rows 2))
                                        rows columns datatype))))

;; ══ THE ACTIONS' WORDS OVER THE MATH'S VERBS ═════════════════════════════════════════════════════════════════════════════
;; ⚖ 2026-12-06 "2.13 and 2.14 we can probably maintain some defuns for deltanet and rope that name the action rather than
;; the math" · "actually no zzpackage, there is no point. matrix operand will maintain their existance if they change via
;; the defun indirection, so we are the ones that maintain the redirects when an operand changes": each takes its
;; arguments as a program has written them — a plane of floats and its shape, halves and their counts — and types them
;; for the matrix's and the vector's verbs, so a program's call stays as it is when the math under it changes.

;; DeltaNet's state update: the state, key_dimension rows of value_dimension floats, decayed by e^log_decay and given the
;; outer product of the key and the delta.
(defun (nn__deltanet__rank_1_update state key delta log_decay key_dimension value_dimension)
  (nn__matrix__decay_add_outer (nn__matrix__create_fp32 state key_dimension value_dimension) log_decay
                               (nn__vector__view key 0 key_dimension nn__vector__datatype__fp16)
                               (nn__vector__view delta 0 value_dimension nn__vector__datatype__fp16)))

;; DeltaNet's readout: the state, key_dimension rows of value_dimension floats, read by a query or a key into out —
;; out[j] = Σ_i state[i][j] · query[i].
(defun (nn__vector__deltanet_readout state query out key_dimension value_dimension)
  (nn__vector__matrix_transpose_multiply_vector (nn__matrix__create_fp32 state key_dimension value_dimension)
                                         (nn__vector__view query 0 key_dimension nn__vector__datatype__fp16)
                                         (nn__vector__view out 0 value_dimension nn__vector__datatype__fp16)))

;; DeltaNet's step at one token, every head in one launch: the state, value_heads squares of head_dimension floats; the
;; convolution's output, the queries then the keys (key_heads each) then the values; the gate's projection, the write
;; strengths and the log decays, the gated norm's weight, out; and the gate function, 'silu or 'sigmoid.
(defun (nn__vector__deltanet_step state convolved gate beta log_decay norm_weight out key_heads value_heads head_dimension
                           gate_function)
  (nn__vector__delta_update_readout_rmsnorm_gate
    (nn__matrix__create_fp32 state (* value_heads head_dimension) head_dimension)
    (nn__vector__view convolved 0 (* (+ (* 2 key_heads) value_heads) head_dimension) nn__vector__datatype__fp16)
    (nn__vector__view gate 0 (* value_heads head_dimension) nn__vector__datatype__fp16)
    (nn__vector__view beta 0 value_heads nn__vector__datatype__fp16)
    (nn__vector__view log_decay 0 value_heads nn__vector__datatype__fp16)
    (nn__vector__view norm_weight 0 head_dimension nn__vector__datatype__fp16)
    (nn__vector__view out 0 (* value_heads head_dimension) nn__vector__datatype__fp16)
    gate_function))

;; RoPE: every head of values, heads of head_dimension halves, turned at the position whose angles — head_dimension
;; floats, the cosines then the sines — nn__vector__rope_angles made, into out, which may be values.
(defun (nn__vector__rope_apply values angles out heads head_dimension)
  (nn__vector__rotate_halves (nn__vector__view values 0 (* heads head_dimension) nn__vector__datatype__fp16)
                             (nn__vector__view angles 0 head_dimension nn__vector__datatype__fp32)
                             (nn__vector__view out 0 (* heads head_dimension) nn__vector__datatype__fp16)
                             head_dimension))

;; RoPE on adjacent pairs: the first rotated halves of each of heads heads, a head head_stride halves on, values from head
;; 0's first turned half; the angles rotated floats, the cosines then the sines; inverse 1 turns them back.
(defun (nn__vector__rope_interleaved values angles out heads head_stride rotated inverse)
  (nn__vector__rotate_adjacent_pairs
    (nn__vector__view values 0 (+ (* (- heads 1) head_stride) rotated) nn__vector__datatype__fp16)
    (nn__vector__view angles 0 rotated nn__vector__datatype__fp32)
    (nn__vector__view out 0 (+ (* (- heads 1) head_stride) rotated) nn__vector__datatype__fp16)
    head_stride rotated inverse))
