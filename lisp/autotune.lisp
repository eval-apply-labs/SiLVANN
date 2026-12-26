;; THE AUTOTUNE AS A PROGRAM (v4 part 3, M5) — the rates of the six products on the model's own matrices, and the room the
;; worker's memory has left, for the model's program to choose from.
;;
;; ⚖ 2026-12-23 the architect: "autotune will give a program the rates and then the program can choose where each setup is
;; worth the tradeoff … autotune would just say "exact reads a gemm in 10 milliseconds, fastfloat in 4 and int8 in 3" and
;; it is on program developers to decide what deserves precision and what can be sped up. this makes the autotune a lot
;; smaller than it is now, it can also say how much of the cache a program can hold". So this file measures and says; it
;; chooses nothing. The six products (src/docs/design/nn_six_products_contracts.md): a GEMV — one row — and a GEMM — a
;; prompt's CHUNK rows — under each contract, exact, fast float and fast int8, each timed as one list of products over the
;; matrices the family names (`autotune_matrices`: a layer of each kind, as the family's load program reads them from
;; their slots), its inputs and answers in a region of the worker's memory reserved for the measure and let go after it.
;;
;; Measured only where the program allows a contract faster than exact (`autotune_allows_fast`); by default RATES holds the
;; room alone. RATES, a sealed dictionary: `gemv_exact` `gemv_fastfloat` `gemv_int8` `gemm_exact` `gemm_fastfloat` `gemm_int8` — the
;; nanoseconds one list of them takes, the best of AUTOTUNE_ROUNDS rounds of AUTOTUNE_RUNS runs — and `cache_room`, the
;; bytes a reservation on the worker can still take once the model stands (`sys__memory__available`). The rates are kept in
;; AUTOTUNE_FILE as names and numbers joined by underscores (the starting sheet §8b.3: no text literals in programs) and
;; read from it at the next boot rather than measured again (`sys__dictionary__of_words`); the room is the boot's own.
;;
;; What it reads: AUTOTUNE_FILE — the file's path, bound by the start, keyed by the cards and the release as autotune.json's
;; choice is (▶ qwen3_5.py `program_values`), 0 for no autotune ·
;; CHUNK CARD_DEVICE ON_PROCESSOR · the family's `(autotune_matrices)`: a node array `(matrices count)`, its first `count`
;; cells node arrays `(matrix rows columns)`. `reserve_working` and `expect` are lisp/load_base.lisp's.

;; the measure's settings and the program's default allowance, bound before `(autotune)`; a program changes them after.
;; ⚖ 2026-12-24 "allow the fastgemm as well in the autotune when something is wholly on card": exact and fast float where
;; the model runs wholly on the card — the family's `(autotune_wholly_on_card)`: no CPU worker, no experts, embedding or
;; products on the CPU — and exact alone otherwise
(defun (autotune_defaults)
  (let ((allowed (if (autotune_wholly_on_card) (sys__node_array__of 'exact 'fastfloat) (sys__node_array__of 'exact))))
    (bind 'AUTOTUNE_ROUNDS 3)
    (bind 'AUTOTUNE_RUNS 10)
    (bind 'AUTOTUNE_LONG_NS 50000000)
    (bind 'AUTOTUNE_ALLOW_GEMV allowed)
    (bind 'AUTOTUNE_ALLOW_GEMM allowed)))

(defun (autotune_contract name)
  (if (eq? name 'exact) nn__products__exact (if (eq? name 'fastfloat) nn__products__fastfloat nn__products__fastint8)))

;; the most of the matrices' columns, and the sum of their rows: the input's width, and the answers' span
(defun (autotune_widths matrices count)
  (let ((index 0) (columns 0) (rows 0))
    (while '(< index count)
           '(let ((entry (nth matrices index)))
              (if (< columns (nth entry 2)) (set! columns (nth entry 2)) 0)
              (set! rows (+ rows (nth entry 1)))
              (set! index (+ index 1))))
    (sys__node_array__of columns rows)))

;; one list of products under `contract` over every matrix, `rows` rows of input each (1, a GEMV; CHUNK, a GEMM): the input
;; the region's first CHUNK × `columns` halves, each matrix's answer its own span after it
(defun (autotune_list contract matrices count region rows columns)
  (let ((entries (sys__node_array__make count)) (index 0) (at (* CHUNK columns)))
    (while '(< index count)
           '(let ((entry (nth matrices index)))
              (let ((width (nth entry 2)) (height (nth entry 1)))
                (sys__node_array__set entries index
                  (sys__node_array__of
                    (if (eq? rows 1)
                        (nn__vector__view region 0 width nn__vector__datatype__fp16)
                        (nn__matrix__create_fp16 (nn__vector__view region 0 (* rows width) nn__vector__datatype__fp16) rows width))
                    (nth entry 0)
                    (if (eq? rows 1)
                        (nn__vector__view region at height nn__vector__datatype__fp16)
                        (nn__matrix__create_fp16 (nn__vector__view region at (* rows height) nn__vector__datatype__fp16) rows height))))
                (set! at (+ at (* CHUNK height)))
                (set! index (+ index 1)))))
    (nn__products__of (autotune_contract contract) entries)))

;; the nanoseconds a list takes, the best of AUTOTUNE_ROUNDS rounds of AUTOTUNE_RUNS runs, after one run that warms it; a
;; round ends when the card has answered (an element of `probe` read back). A list whose first run took AUTOTUNE_LONG_NS
;; or more is read by that run alone: a product that slow is not chosen on a few percent, and a boot's first measure stays
;; a run of each (MEASURED: the 4B's two layers' GEMMs through nn's generic body ~28 s a run on node-01's MI50)
(defun (autotune_time list probe)
  (let ((round 0) (best 0) (first (sys__clock__now_ns)))
    (nn__products__run list)
    (nn__vector__elements_at probe '(0))
    (if (< (- (sys__clock__now_ns) first) AUTOTUNE_LONG_NS) 0
        (begin (set! best (- (sys__clock__now_ns) first))
               (set! round AUTOTUNE_ROUNDS)))
    (while '(< round AUTOTUNE_ROUNDS)
           '(let ((run 0) (start (sys__clock__now_ns)))
              (while '(< run AUTOTUNE_RUNS) '(begin (nn__products__run list) (set! run (+ run 1))))
              (nn__vector__elements_at probe '(0))
              (let ((took (sys__int__quotient (- (sys__clock__now_ns) start) AUTOTUNE_RUNS)))
                (if (if (eq? best 0) #t (< took best)) (set! best took) 0))
              (set! round (+ round 1))))
    best))

;; the rates the list route serves at speed, on the family's matrices, as names and numbers joined by underscores: the GEMV
;; under exact and fast float. ⚖ 2026-12-24 "until the typed lists hand GEMM and int8 entries to the family's doors (4.0.1),
;; the autotune times only what the list route serves at speed (the GEMV entries) and records the GEMM entries as not timed":
;; on AMD the list sends a GEMM-shaped entry and an int8 one to nn's body (MEASURED: 28 – 66 s the 4B's two layers, the
;; record's step 2), so the GEMMs and the int8 GEMV are not timed and RATES holds no rate for them — a kind with no rate
;; for an allowed contract keeps the first it allows (`fastest_allowed`). `autotune_list` makes the GEMM lists too, for when
;; the doors take them.
(defun (autotune_measure)
  (let ((named (autotune_matrices)))
    (let ((matrices (nth named 0)) (count (nth named 1)) (widths 0) (region 0) (probe 0))
      (set! widths (autotune_widths matrices count))
      (set! region (expect (reserve_working (* 2 (* CHUNK (+ (nth widths 0) (nth widths 1)))))))
      (set! probe (nn__vector__view region (* CHUNK (nth widths 0)) 1 nn__vector__datatype__fp16))
      (expect (nn__vector__fill (nn__vector__view region 0 (* CHUNK (nth widths 0)) nn__vector__datatype__fp16) 0.25))
      (sys__string__concatenate
        'gemv_exact_ (autotune_time (autotune_list 'exact matrices count region 1 (nth widths 0)) probe)
        '_gemv_fastfloat_ (autotune_time (autotune_list 'fastfloat matrices count region 1 (nth widths 0)) probe)))))

;; the room a reservation on the worker can still take: the card's memory, or the host's RAM on a processor
(defun (autotune_room)
  (if ON_PROCESSOR
      (sys__memory__available sys__memory__class__host_ram 0)
      (sys__memory__available sys__memory__class__card CARD_DEVICE)))

;; whether an allowance names a contract other than exact: what the six rates are measured for
(defun (autotune_allows_fast allowed)
  (let ((index 0) (fast #f) (count (sys__node_array__length allowed)))
    (while '(< index count)
           '(begin (if (eq? (nth allowed index) 'exact) 0 (set! fast #t))
                   (set! index (+ index 1))))
    fast))

;; RATES: the boot's room, and — where the program allows a contract faster than exact (⚖ 2026-12-24 "the program autotune
;; measures only when the program allows a contract faster than exact") — the six rates: the file's where AUTOTUNE_FILE
;; holds them, else measured and written there. By default nothing is measured.
(defun (autotune)
  (if (eq? AUTOTUNE_FILE 0)
      0
      (if (if (autotune_allows_fast AUTOTUNE_ALLOW_GEMV) #t (autotune_allows_fast AUTOTUNE_ALLOW_GEMM))
          (autotune_rates)
          (bind 'RATES (expect (sys__dictionary__of_words (sys__string__concatenate 'cache_room_ (autotune_room))))))))

(defun (autotune_rates)
  (let ((rates (if (sys__path__exists AUTOTUNE_FILE)
                   (let ((file (sys__file__open AUTOTUNE_FILE)))
                     (let ((text (sys__file__read_text file)))
                       (sys__file__close file)
                       text))
                   (let ((measured (autotune_measure)))
                     (expect (sys__file__write AUTOTUNE_FILE measured))
                     measured))))
    (bind 'RATES (expect (sys__dictionary__of_words (sys__string__concatenate rates '_cache_room_ (autotune_room)))))))


;; ── the program's choice from the rates ──────────────────────────────────────────────────────────────────────────────
;; ⚖ "it is on program developers to decide what deserves precision and what can be sped up": a program names, for each of
;; its kinds of product (`gemv`, `gemm`), the contracts it allows, and takes the fastest of them by RATES. Its default allows
;; only `exact` — nn's order, the answer today's — so a program that says nothing keeps today's arithmetic, whatever the
;; rates say; one that allows `fastfloat` or `int8` at a site takes them where they measure faster.
;; the fastest by RATES of the contracts `allowed` names for `kind`, of those RATES holds a rate for; the first allowed where
;; it holds none (a kind not timed)
(defun (fastest_allowed kind allowed)
  (let ((index 0) (best (nth allowed 0)) (best_rate 0) (count (sys__node_array__length allowed)))
    (while '(< index count)
           '(let ((key (sys__string__concatenate kind '_ (nth allowed index))))
              (if (sys__dictionary__has RATES key)
                  (let ((rate (sys__dictionary__get RATES key)))
                    (if (if (eq? best_rate 0) #t (< rate best_rate))
                        (begin (set! best (nth allowed index)) (set! best_rate rate))
                        0))
                  0)
              (set! index (+ index 1))))
    (autotune_contract best)))

;; PRODUCTS_DECODE and PRODUCTS_PROMPT: the contract a position's products and a prompt's rows run under, the fastest of
;; AUTOTUNE_ALLOW_GEMV and AUTOTUNE_ALLOW_GEMM — `exact` alone unless the program allows more before it chooses
(defun (choose_products)
  (begin
    (bind 'PRODUCTS_DECODE (fastest_allowed 'gemv AUTOTUNE_ALLOW_GEMV))
    (bind 'PRODUCTS_PROMPT (fastest_allowed 'gemm AUTOTUNE_ALLOW_GEMM))))
