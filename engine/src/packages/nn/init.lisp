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

;; ══ THE GENERICS — A TYPED WORD BUILT BY ITS NAME AND CALLED ═════════════════════════════════════════════════════════════
;; ⚖ 2026-12-10 "the tq4 c verb is likely fine as long as it has the specific wrappers, because we want the method to call
;; the function by string construction" · "go with b": a generic reads its operands' datatypes, builds the name of the
;; typed word they name with sys__string__concatenate and sys__string__to_name, and calls it with funcall. An input the
;; typed word does not take is converted first, by the conversion built by its name the same way, into scratch shaped
;; like it (nn__vector__getnew_like, nn__matrix__getnew_like), and the product converted into out's datatype; every size,
;; and every refusal of one, is the typed word's and the conversions' own, in C. Each step that may fail is asked
;; sys__error__is, and the first error is the generic's answer, its fault word the one raised. A pair no typed word takes
;; is refused (NMDT, nn__matrix__fault__datatype).

;; the weights times a vector, into out: the typed operator the weights' datatype names, called by its name — an input it
;; does not take converted first, and the product converted into out's datatype, fp16 or tqfp16. The operator is
;; nn__vector__matrix_multiply_vector_tq4_tqfp16_fp16 for a TurboQuant matrix at 4 bits, _fp16_fp16_fp16 for an fp16 one; an
;; fp16 input is turned into tqfp16 for a TurboQuant matrix, a tqfp16 one turned back into fp16 for an fp16 matrix.
;; Weights that are no matrix answer nn__matrix__datatype's refusal; weights no operator takes, or an input or out neither
;; fp16 nor tqfp16, are refused (NMDT).
(defun (nn__vector__matrix_multiply_vector weights in out)
  (let ((weights_datatype (nn__matrix__datatype weights))
        (input_datatype (nn__vector__datatype in))
        (out_datatype (nn__vector__datatype out)))
    (if (sys__error__is weights_datatype)
        weights_datatype
        (let ((takes (if (eq? weights_datatype 'fp16) 'fp16 'tqfp16)))
          (let ((operator (sys__string__to_name (sys__string__concatenate 'nn__vector__matrix_multiply_vector_
                                                                         weights_datatype '_ takes '_fp16))))
            (if (and (sys__verb__has operator)
                     (or (eq? input_datatype 'fp16) (eq? input_datatype 'tqfp16))
                     (or (eq? out_datatype 'fp16) (eq? out_datatype 'tqfp16)))
                (let ((input (if (eq? input_datatype takes)
                                 in
                                 (let ((turned (nn__vector__getnew_like in (if (eq? takes 'fp16) nn__vector__datatype__fp16
                                                                                                nn__vector__datatype__tqfp16))))
                                   (if (sys__error__is turned)
                                       turned
                                       (funcall (sys__string__to_name (sys__string__concatenate 'nn__vector__convert_
                                                                                               input_datatype '_ takes))
                                                in turned))))))
                  (if (sys__error__is input)
                      input
                      (if (eq? out_datatype 'fp16)
                          (funcall operator weights input out)
                          (let ((product (nn__vector__getnew_like out nn__vector__datatype__fp16)))
                            (if (sys__error__is product)
                                product
                                (let ((multiplied (funcall operator weights input product)))
                                  (if (sys__error__is multiplied)
                                      multiplied
                                      (funcall (sys__string__to_name (sys__string__concatenate 'nn__vector__convert_fp16_
                                                                                              out_datatype))
                                               product out))))))))
                (sys__object__create sys__error nn__matrix__fault__datatype)))))))

;; the weights times a matrix of inputs, a row each, into out, a row a product: the typed operator the weights' datatype
;; names, called by its name — inputs it does not take converted first, and the products converted into out's datatype,
;; fp16 or tqfp16. The operator is nn__matrix__matrix_multiply_tq4_tqfp16_fp16 for a TurboQuant matrix at 4 bits,
;; _fp16_fp16_fp16 for an fp16 one. Weights that are no matrix answer nn__matrix__datatype's refusal; weights no operator
;; takes, or inputs or out neither fp16 nor tqfp16, are refused (NMDT).
(defun (nn__matrix__matrix_multiply weights in out)
  (let ((weights_datatype (nn__matrix__datatype weights))
        (input_datatype (nn__matrix__datatype in))
        (out_datatype (nn__matrix__datatype out)))
    (if (sys__error__is weights_datatype)
        weights_datatype
        (let ((takes (if (eq? weights_datatype 'fp16) 'fp16 'tqfp16)))
          (let ((operator (sys__string__to_name (sys__string__concatenate 'nn__matrix__matrix_multiply_
                                                                         weights_datatype '_ takes '_fp16))))
            (if (and (sys__verb__has operator)
                     (or (eq? input_datatype 'fp16) (eq? input_datatype 'tqfp16))
                     (or (eq? out_datatype 'fp16) (eq? out_datatype 'tqfp16)))
                (let ((input (if (eq? input_datatype takes)
                                 in
                                 (let ((turned (nn__matrix__getnew_like in (if (eq? takes 'fp16) nn__matrix__datatype__fp16
                                                                                                nn__matrix__datatype__tqfp16))))
                                   (if (sys__error__is turned)
                                       turned
                                       (funcall (sys__string__to_name (sys__string__concatenate 'nn__matrix__convert_
                                                                                               input_datatype '_ takes))
                                                in turned))))))
                  (if (sys__error__is input)
                      input
                      (if (eq? out_datatype 'fp16)
                          (funcall operator weights input out)
                          (let ((product (nn__matrix__getnew_like out nn__matrix__datatype__fp16)))
                            (if (sys__error__is product)
                                product
                                (let ((multiplied (funcall operator weights input product)))
                                  (if (sys__error__is multiplied)
                                      multiplied
                                      (funcall (sys__string__to_name (sys__string__concatenate 'nn__matrix__convert_fp16_
                                                                                              out_datatype))
                                               product out))))))))
                (sys__object__create sys__error nn__matrix__fault__datatype)))))))

;; the matrix into out, a matrix of its shape, in out's datatype: the conversion the pair of datatypes names, called by its
;; name — fp16 and a TurboQuant width, which no one word joins, through tqfp16. The conversion is
;; nn__matrix__convert_tq4_tqfp16, _tqfp16_tq8, _fp16_tqfp16, a datatype into itself _tq8_tq8 …; fp16 into TurboQuant is
;; turned and encoded, TurboQuant into fp16 decoded and turned back, in scratch of the matrix's shape. A pair with no
;; conversion, or an operand that is no matrix, is refused (NMDT).
(defun (nn__matrix__convert matrix out)
  (let ((from (nn__matrix__datatype matrix))
        (to (nn__matrix__datatype out)))
    (if (or (sys__error__is from) (sys__error__is to))
        (sys__object__create sys__error nn__matrix__fault__datatype)
        (let ((conversion (sys__string__to_name (sys__string__concatenate 'nn__matrix__convert_ from '_ to))))
          (if (sys__verb__has conversion)
              (funcall conversion matrix out)
              (let ((into_turned (sys__string__to_name (sys__string__concatenate 'nn__matrix__convert_ from '_tqfp16)))
                    (out_of_turned (sys__string__to_name (sys__string__concatenate 'nn__matrix__convert_tqfp16_ to))))
                (if (and (or (eq? from 'fp16) (eq? to 'fp16)) (sys__verb__has into_turned) (sys__verb__has out_of_turned))
                    (let ((turned (nn__matrix__getnew_like matrix nn__matrix__datatype__tqfp16)))
                      (if (sys__error__is turned)
                          turned
                          (let ((converted (funcall into_turned matrix turned)))
                            (if (sys__error__is converted)
                                converted
                                (funcall out_of_turned turned out)))))
                    (sys__object__create sys__error nn__matrix__fault__datatype))))))))
