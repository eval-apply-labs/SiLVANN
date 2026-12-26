#ifndef SILVANN__PACKAGES_SYS_CPU_OPCODES_LOADER__ABI_CUH
#define SILVANN__PACKAGES_SYS_CPU_OPCODES_LOADER__ABI_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdio.h>
#include "../region.cuh"         /* a file read into a region */
#include "../file_roots.cuh"     /* where a program may read and write a file */
#include "../error.cuh"          /* an error carrying a sentence */
#include "../string.cuh"         /* a number's digits as a string */
#include "../symbol.cuh"         /* a quoted name's spelling */
#include "../json.cuh"           /* a model's config read into values */
#include "opcodes.cuh"           /* how a verb answers, and how it refuses */
#include "verb_abi.cuh"          /* the verb boundary, and the adapter it makes */

/* ══ THE LOADER'S WORDS — WHAT A MODEL'S BOOT FROM THE PROGRAM CALLS (v4 part 3, M1; the audit's V1, V2, V6, V9, V10,
 * V14, V15) ═══════════════════════════════════════════════════════════════════════════════════════════════════════════
 * ⚖ 2026-12-14 *"the python should leave you the blob of freemem and then a chunk of memory and a couple of lisp function
 * should do the standing up of the engine"*. A file's bytes go into a region (`sys__file__read`, `sys__file__read_rows`) —
 * into a card's buffer through nn's `nn__buffer__read_file` — never through an address a program holds; the program asks
 * a file's size and a path's being there, reads a clock, spells a number, refuses in a sentence, and writes a file of
 * text (a bindings file an autotune measures). */

#define SYS__LOADER__PATH_MAX 4096u

/* The string a cell spells: a string's own, or a quoted name's — `*held` set where it came with a hold the caller gives
 * back. 0 for anything else. */
static __device__ inline uint64_t sys_abi__loader__zzprivate_text(const sys__heap_node* cell, bool* held) {
    *held = false;
    if (cell->dtype == SYS__KIND__OBJECT_REFERENCE && sys__string__is(cell->args[0])) return cell->args[0];
    if (cell->dtype == SYS__KIND__QUOTED_STRING_NAME) return cell->args[0];
    if (cell->dtype != SYS__KIND__QUOTED_NAME) return 0ull;
    const sys__heap_node spelled = sys__symbol__name(cell->args[0]);
    if (spelled.dtype != SYS__KIND__OBJECT_REFERENCE) return 0ull;
    *held = true;
    return spelled.args[0];
}

/* A path a cell spells, into `path` with its end: false for a cell that spells none or one too long. */
static __device__ inline bool sys_abi__loader__zzprivate_path(const sys__heap_node* cell, char* path) {
    bool held = false;
    const uint64_t string = sys_abi__loader__zzprivate_text(cell, &held);
    const bool fits = string != 0ull && sys__string__length(string) < SYS__LOADER__PATH_MAX;
    if (fits) {
        const uint64_t n = sys__string__length(string);
        const uint8_t* bytes = sys__string__bytes(string);
        for (uint64_t i = 0ull; i < n; ++i) path[i] = (char)bytes[i];
        path[n] = '\0';
    }
    if (held) (void)sys__heap_object__release(string);
    return fits;
}

static __device__ inline sys__heap_node sys_abi__loader__zzprivate_number(uint64_t value) {
    sys__heap_node n = sys__heap_node__nothing();
    n.dtype = SYS__KIND__VALUE_INT; n.args[0] = value;
    return n;
}

/* Every operand of `argv` from `first` an int: false where one is not. */
static __device__ inline bool sys_abi__loader__zzprivate_ints(const sys__heap_node* argv, unsigned first, unsigned last) {
    for (unsigned i = first; i <= last; ++i) if (argv[i].dtype != SYS__KIND__VALUE_INT) return false;
    return true;
}

/* `(sys__file__read handle:int offset:int bytes:int destination:region) -> int` — `bytes` of the file from `offset` into
 * the region from its first byte; the bytes read. More than the region spans is refused (MOOB), a span the file has not
 * (SFRD), no region (MENO), a handle that names no open file (OPCT). A card's buffer is read with `nn__buffer__read_file`. */
static __device__ sys__heap_node sys_abi__file__read(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys_abi__loader__zzprivate_ints(argv, 0u, 2u) || !sys__heap_node__carries_reference(argv[3].dtype))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t fault_reason = sys_base__file__read_rows(argv[0].args[0], argv[1].args[0], argv[2].args[0], 1ull, 0ull,
                                                            argv[3].args[0]);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return sys_abi__loader__zzprivate_number(argv[2].args[0]);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__file__read)

/* `(sys__file__read_rows handle:int offset:int row_bytes:int rows:int stride:int destination:region) -> int` — `rows`
 * rows of `row_bytes`, the first at `offset` and each `stride` past the one before, into the region one after another:
 * a tensor's column cut, an expert's part; the bytes read. Refused as `sys__file__read` refuses. */
static __device__ sys__heap_node sys_abi__file__read_rows(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 6u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (!sys_abi__loader__zzprivate_ints(argv, 0u, 4u) || !sys__heap_node__carries_reference(argv[5].dtype))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t fault_reason = sys_base__file__read_rows(argv[0].args[0], argv[1].args[0], argv[2].args[0],
                                                            argv[3].args[0], argv[4].args[0], argv[5].args[0]);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return sys_abi__loader__zzprivate_number(argv[2].args[0] * argv[3].args[0]);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__file__read_rows)

/* `(sys__file__size handle:int) -> int` — the file's bytes. A handle that names no open file refused (OPCT). */
static __device__ sys__heap_node sys_abi__file__size(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || !sys_base__file__issued(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const int64_t size = sys_os__file__size((sys_os__file)sys_base__file__descriptor(argv[0].args[0]));
    if (size < 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys_abi__loader__zzprivate_number((uint64_t)size);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__file__size)

/* `(sys__file__read_text handle:int) -> string` — the whole file as a string: a model's config.json, for
 * `sys__json__parse` (NN-327). A file longer than one string holds refused (STRL), a handle that names no open file
 * (OPCT), a read the system refused (SFRD). */
static __device__ sys__heap_node sys_abi__file__read_text(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT || !sys_base__file__issued(argv[0].args[0]))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const sys_os__file file = (sys_os__file)sys_base__file__descriptor(argv[0].args[0]);
    const int64_t size = sys_os__file__size(file);
    if (size < 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if ((uint64_t)size > SYS__JSON__TEXT_BYTES_MAX) return sys__engine__abi__error(SYS__STRING__FAULT_LONG);
    uint8_t* text = (uint8_t*)malloc((size_t)size + 1u);
    if (text == 0) return sys__engine__abi__error(SYS__FILE__FAULT_READ);
    uint64_t done = 0ull;
    while (done < (uint64_t)size) {
        const int64_t read = sys_os__file__read_at(file, text + done, (size_t)((uint64_t)size - done), done);
        if (read <= 0) break;
        done += (uint64_t)read;
    }
    const uint64_t string = done == (uint64_t)size ? sys__string__create(text, done) : 0ull;
    free(text);
    if (done != (uint64_t)size) return sys__engine__abi__error(SYS__FILE__FAULT_READ);
    if (string == 0ull) return sys__heap_node__nothing();             /* the making already raised */
    return sys__heap_object__reference_to(string);                    /* the making's hold, handed over */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__file__read_text)

/* `(sys__json__parse text:string) -> any` — a JSON text read into the language's values (▶ `cpu/json.cuh`): an object a
 * sealed dictionary keyed by the names its keys spell, an array a node array, a string a string, a number an int or a
 * real, true and false #t and #f, null nothing. A model's program reads its config with it (NN-327): `(sys__json__parse
 * (sys__file__read_text PACK_CONFIG_FILE))`. A text that is not JSON refused (JSNT), one nested too deep (JSND), anything
 * but a text (TYPE). */
static __device__ sys__heap_node sys_abi__json__parse(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    bool held = false;
    const uint64_t text = sys_abi__loader__zzprivate_text(&argv[0], &held);
    if (text == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node value = sys__heap_node__nothing();
    const uint64_t fault_reason = sys__json__read(sys__string__bytes(text), sys__string__length(text), &value);
    if (held) (void)sys__heap_object__release(text);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return value;                                                     /* held where an object: the bridge gives it back */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__json__parse)

/* `(sys__dictionary__of_words text) -> dictionary` — a text of names and numbers joined by underscores read into a sealed
 * dictionary of ints (▶ `cpu/json.cuh`, `sys__json__words`): `gemv_exact_7200_cache_room_1073741824` the name `gemv_exact`
 * 7200 and `cache_room` 1073741824 — an autotune's file, which a program writes with `sys__string__concatenate` and reads
 * back with `sys__file__read_text` (M5). A text that is not names and numbers in turn refused (JSNW), anything but a text
 * (TYPE). */
static __device__ sys__heap_node sys_abi__dictionary__of_words(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    bool held = false;
    const uint64_t text = sys_abi__loader__zzprivate_text(&argv[0], &held);
    if (text == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    sys__heap_node value = sys__heap_node__nothing();
    const uint64_t fault_reason = sys__json__words(sys__string__bytes(text), sys__string__length(text), &value);
    if (held) (void)sys__heap_object__release(text);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return value;
}
SYS__ENGINE__ABI__ENTRY(sys_abi__dictionary__of_words)

/* `(sys__file__write 'path:name text:string) -> int` — the text's bytes as the file at the path, made where there is none
 * and emptied where there is; the bytes written — only under a folder the boot named (the model folder; a workspace
 * where the boot has one), the path resolved first, every `..` and link followed. The first word that writes on the
 * host: a bindings file a program's autotune measures. A path outside every folder named, or no folder named, refused
 * (SFFN); a path or text it cannot spell (OPCT); a folder not there, or a file the system would not write (SFWR). */
static __device__ sys__heap_node sys_abi__file__write(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    char path[SYS__LOADER__PATH_MAX];
    if (!sys_abi__loader__zzprivate_path(&argv[0], path)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    bool held = false;
    const uint64_t text = sys_abi__loader__zzprivate_text(&argv[1], &held);
    if (text == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    char target[SYS_BASE__FILE__PATH_MAX];
    const uint64_t fenced = sys_base__file__target(path, target);
    if (fenced != 0ull) {
        if (held) (void)sys__heap_object__release(text);
        return sys__engine__abi__error(fenced);
    }
    const uint64_t length = sys__string__length(text);
    const uint8_t* bytes = sys__string__bytes(text);
    const sys_os__file file = sys_os__file__create(target);
    uint64_t done = 0ull;
    while (file >= 0 && done < length) {
        const int64_t wrote = sys_os__file__write_at(file, bytes + done, (size_t)(length - done), done);
        if (wrote <= 0) break;
        done += (uint64_t)wrote;
    }
    if (file >= 0) sys_os__file__close(file);
    if (held) (void)sys__heap_object__release(text);
    if (file < 0 || done != length) return sys__engine__abi__error(SYS__FILE__FAULT_WRITE);
    return sys_abi__loader__zzprivate_number(length);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__file__write)

/* `(sys__path__exists 'path:name) -> truth` — #t where the path names a file or a folder, #f where it names nothing. A
 * path it cannot spell refused (OPCT). */
static __device__ sys__heap_node sys_abi__path__exists(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    char path[SYS__LOADER__PATH_MAX];
    if (!sys_abi__loader__zzprivate_path(&argv[0], path)) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__opcodes__truth(sys_os__path__exists(path));
}
SYS__ENGINE__ABI__ENTRY(sys_abi__path__exists)

/* `(sys__clock__now_ns) -> int` — a monotonic clock's reading in nanoseconds: two readings' difference is the time between
 * them; the reading itself means nothing. */
static __device__ sys__heap_node sys_abi__clock__now_ns(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)argv; (void)ctx;
    if (argc != 0u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    struct timespec now;
    sys_os__clock__read(&now);
    return sys_abi__loader__zzprivate_number((uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__clock__now_ns)

/* `(sys__string__of_int n:int [width:int]) -> string` — the int's decimal digits as a string, a minus before a negative one,
 * zeros before them up to width digits where a width is given (12 width 3 is "012"): a record's name or a file's built with
 * `sys__string__concatenate` ("layers/" and a layer's number). Anything but an int, or a width outside 0 to 20, refused
 * (OPCT). */
static __device__ sys__heap_node sys_abi__string__of_int(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u && argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argv[0].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argc == 2u && (argv[1].dtype != SYS__KIND__VALUE_INT || argv[1].args[0] > 20ull))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const int64_t n = (int64_t)argv[0].args[0];
    const unsigned width = argc == 2u ? (unsigned)argv[1].args[0] : 0u;
    /* the magnitude's digits, the lowest first, then the zeros the width asks and the minus: 2^63 has 19 digits */
    const uint64_t magnitude = n < 0 ? 0ull - (uint64_t)n : (uint64_t)n;
    char reversed[24];
    unsigned count = 0u;
    uint64_t rest = magnitude;
    do { reversed[count++] = (char)('0' + rest % 10ull); rest /= 10ull; } while (rest != 0ull);
    while (count < width) reversed[count++] = '0';
    if (n < 0) reversed[count++] = '-';
    char digits[24];
    for (unsigned i = 0u; i < count; ++i) digits[i] = reversed[count - 1u - i];
    const uint64_t made = sys__string__create((const uint8_t*)digits, (uint64_t)count);
    if (made == 0ull) return sys__heap_node__nothing();            /* the making already raised */
    return sys__heap_object__reference_to(made);                    /* the string's own hold, handed over */
}
SYS__ENGINE__ABI__ENTRY(sys_abi__string__of_int)

/* `(sys__error__refuse text:string [word:int]) -> error` — an error carrying a sentence the host prints with it: a load
 * refused in the program's own words. Its fault word is ERRF, or the word given (`sys__memory__fault__not_reserved` …).
 * A text it cannot spell refused (OPCT). */
static __device__ sys__heap_node sys_abi__error__refuse(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u && argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    if (argc == 2u && (argv[1].dtype != SYS__KIND__VALUE_INT || argv[1].args[0] == 0ull))
        return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    bool held = false;
    const uint64_t text = sys_abi__loader__zzprivate_text(&argv[0], &held);
    if (text == 0ull) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t made = sys__error__make_with_text(argc == 2u ? argv[1].args[0] : SYS__ERROR__FAULT_REFUSED, text);
    if (held) (void)sys__heap_object__release(text);
    if (made == 0ull) return sys__heap_node__nothing();            /* the making already raised */
    return sys__heap_object__reference_to(made);
}
SYS__ENGINE__ABI__ENTRY(sys_abi__error__refuse)

#endif /* SILVANN__PACKAGES_SYS_CPU_OPCODES_LOADER__ABI_CUH */
