#ifndef SILVANN__PACKAGES_SYS_CPU_JSON_CUH
#define SILVANN__PACKAGES_SYS_CPU_JSON_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include <stdlib.h>                    /* a real's digits read by the system's own reader, and a string's room */
#include <string.h>                    /* a real's bits taken as a word */
#include "fault__header.cuh"           /* how a refusal is said */
#include "heap_node__header.cuh"       /* the node every value in this language is made of */
#include "heap_object__header.cuh"     /* holds and references */
#include "string.cuh"                  /* a JSON string becomes one */
#include "symbol.cuh"                  /* an object's key becomes the name it spells */
#include "dictionary.cuh"              /* an object becomes one */
#include "node_array__header.cuh"      /* an array becomes one */
#include "list__header.cuh"            /* its values gathered first */
#include "opcodes/opcodes.cuh"          /* true and false, from their one producer */
#include "../contracts/objects/json.cuh" /* its fault words and its depth */

/* ══ A JSON TEXT READ INTO THE LANGUAGE'S VALUES — a model's config.json, for its program (NN-327) ══════════════════
 * ⚖ 2026-12-23 *"reading the model's config should be a backlog item, from sys__file__read to mapping the json into a
 * dictionary of key value pairs"* · *"we have the dictionary data structure already, that works with key and value"*.
 * What a JSON value becomes:
 *     object       a dictionary, sealed, each key the name its text spells — so `(sys__dictionary__get config
 *                  'hidden_size)` reads it — and each value as below
 *     array        a node array, read by `nth`; an empty array nothing
 *     string       a string
 *     number       an int where it is written with no fraction and no exponent and fits 64 bits, else a real (the
 *                  float64 the C library's reader rounds it to, as Python's `json` does)
 *     true false   #t #f
 *     null         nothing — as a key a dictionary does not hold reads
 * The text is read whole and must be one value, spaces around it; anything else refused JSNT, nesting past
 * SYS__JSON__DEPTH JSND. ⛳ IN C, NOT IN LISP: a Lisp reader would need words for a string's bytes one at a time and for a
 * real's digits rounded as Python's `float` rounds them — the C library's `strtod` is that rounding, and a program reading
 * `rms_norm_eps` must hold the same float64 the Python boot handed over, to the bit (`REASONED`: glibc's `strtod` and
 * CPython's `float` both round correctly). */

typedef struct {
    const uint8_t* bytes;
    uint64_t length;
    uint64_t at;
    uint32_t depth;
} sys__json__reader;

static __device__ inline void sys__json__zzprivate_space(sys__json__reader* reader) {
    while (reader->at < reader->length) {
        const uint8_t byte = reader->bytes[reader->at];
        if (byte != ' ' && byte != '\t' && byte != '\n' && byte != '\r') return;
        reader->at += 1ull;
    }
}

static __device__ inline sys__heap_node sys__json__zzprivate_cell(sys__kind kind, uint64_t word) {
    sys__heap_node cell = sys__heap_node__nothing();
    cell.dtype = kind; cell.num_args = 0u; cell.op_code = 0ull;
    cell.args[0] = word;
    for (uint32_t i = 1u; i < 6u; ++i) cell.args[i] = 0ull;   /* a key's every word: a dictionary compares them all */
    return cell;
}

/* A held value's hold given back. */
static __device__ inline void sys__json__zzprivate_let_go(const sys__heap_node* value) {
    if (sys__heap_node__carries_reference(value->dtype)) (void)sys__heap_object__release(value->args[0]);
}

/* Four hex digits at the reader into `*code`: false where they are not. */
static __device__ inline bool sys__json__zzprivate_hex4(sys__json__reader* reader, uint32_t* code) {
    if (reader->length - reader->at < 4ull) return false;
    uint32_t value = 0u;
    for (unsigned i = 0u; i < 4u; ++i) {
        const uint8_t byte = reader->bytes[reader->at + i];
        uint32_t digit;
        if (byte >= '0' && byte <= '9')      digit = (uint32_t)(byte - '0');
        else if (byte >= 'a' && byte <= 'f') digit = (uint32_t)(byte - 'a') + 10u;
        else if (byte >= 'A' && byte <= 'F') digit = (uint32_t)(byte - 'A') + 10u;
        else return false;
        value = value * 16u + digit;
    }
    reader->at += 4ull;
    *code = value;
    return true;
}

/* A string's text from its opening quote, its escapes undone, into a room of its own the caller frees: its length in
 * `*length`, 0 where the text is not a JSON string (the reader past its closing quote otherwise). A code point is written
 * as UTF-8, a surrogate pair as the one point it spells. */
static __device__ SYS__NOINLINE uint8_t* sys__json__zzprivate_text(sys__json__reader* reader, uint64_t* length) {
    if (reader->at >= reader->length || reader->bytes[reader->at] != '"') return 0;
    reader->at += 1ull;
    /* the text's end first: no decoded text is longer than its spelling */
    uint64_t end = reader->at;
    while (end < reader->length && reader->bytes[end] != '"') end += reader->bytes[end] == '\\' ? 2ull : 1ull;
    if (end >= reader->length) return 0;
    uint8_t* room = (uint8_t*)malloc((size_t)(end - reader->at) + 1u);
    if (room == 0) return 0;
    uint64_t made = 0ull;
    while (reader->at < end) {
        const uint8_t byte = reader->bytes[reader->at++];
        if (byte < 0x20u) { free(room); return 0; }
        if (byte != '\\') { room[made++] = byte; continue; }
        const uint8_t escape = reader->bytes[reader->at++];
        uint32_t code = 0u;
        switch (escape) {
            case '"':  room[made++] = '"';  continue;
            case '\\': room[made++] = '\\'; continue;
            case '/':  room[made++] = '/';  continue;
            case 'b':  room[made++] = 0x08u; continue;
            case 'f':  room[made++] = 0x0Cu; continue;
            case 'n':  room[made++] = 0x0Au; continue;
            case 'r':  room[made++] = 0x0Du; continue;
            case 't':  room[made++] = 0x09u; continue;
            case 'u':  break;
            default:   free(room); return 0;
        }
        if (!sys__json__zzprivate_hex4(reader, &code)) { free(room); return 0; }
        if (code >= 0xD800u && code < 0xDC00u) {              /* a high surrogate: its low one follows */
            uint32_t low = 0u;
            if (reader->at + 2ull > end || reader->bytes[reader->at] != '\\' || reader->bytes[reader->at + 1ull] != 'u') {
                free(room); return 0;
            }
            reader->at += 2ull;
            if (!sys__json__zzprivate_hex4(reader, &low) || low < 0xDC00u || low >= 0xE000u) { free(room); return 0; }
            code = 0x10000u + ((code - 0xD800u) << 10) + (low - 0xDC00u);
        }
        /* a \uXXXX's six bytes or a pair's twelve are never fewer than the UTF-8 they make */
        if (code < 0x80u) {
            room[made++] = (uint8_t)code;
        } else if (code < 0x800u) {
            room[made++] = (uint8_t)(0xC0u | (code >> 6));
            room[made++] = (uint8_t)(0x80u | (code & 0x3Fu));
        } else if (code < 0x10000u) {
            room[made++] = (uint8_t)(0xE0u | (code >> 12));
            room[made++] = (uint8_t)(0x80u | ((code >> 6) & 0x3Fu));
            room[made++] = (uint8_t)(0x80u | (code & 0x3Fu));
        } else {
            room[made++] = (uint8_t)(0xF0u | (code >> 18));
            room[made++] = (uint8_t)(0x80u | ((code >> 12) & 0x3Fu));
            room[made++] = (uint8_t)(0x80u | ((code >> 6) & 0x3Fu));
            room[made++] = (uint8_t)(0x80u | (code & 0x3Fu));
        }
    }
    if (reader->at != end) { free(room); return 0; }
    reader->at = end + 1ull;
    *length = made;
    return room;
}

/* A number at the reader (JSON's grammar: a minus, an integer part with no leading zero, a fraction, an exponent): an int
 * where it has neither fraction nor exponent and fits 64 bits signed, else the float64 `strtod` reads. */
static __device__ inline bool sys__json__zzprivate_number(sys__json__reader* reader, sys__heap_node* out) {
    const uint64_t from = reader->at;
    const uint8_t* b = reader->bytes;
    uint64_t at = from;
    bool real = false;
    if (at < reader->length && b[at] == '-') at += 1ull;
    if (at >= reader->length || b[at] < '0' || b[at] > '9') return false;
    if (b[at] == '0') at += 1ull;
    else while (at < reader->length && b[at] >= '0' && b[at] <= '9') at += 1ull;
    if (at < reader->length && b[at] == '.') {
        real = true;
        at += 1ull;
        if (at >= reader->length || b[at] < '0' || b[at] > '9') return false;
        while (at < reader->length && b[at] >= '0' && b[at] <= '9') at += 1ull;
    }
    if (at < reader->length && (b[at] == 'e' || b[at] == 'E')) {
        real = true;
        at += 1ull;
        if (at < reader->length && (b[at] == '+' || b[at] == '-')) at += 1ull;
        if (at >= reader->length || b[at] < '0' || b[at] > '9') return false;
        while (at < reader->length && b[at] >= '0' && b[at] <= '9') at += 1ull;
    }
    char digits[128];
    if (at - from >= sizeof digits) return false;
    for (uint64_t i = from; i < at; ++i) digits[i - from] = (char)b[i];
    digits[at - from] = '\0';
    reader->at = at;
    if (!real) {
        /* an int, its magnitude checked against 64 bits signed as it is read */
        const bool negative = digits[0] == '-';
        uint64_t magnitude = 0ull;
        bool fits = true;
        for (const char* d = digits + (negative ? 1 : 0); *d != '\0'; ++d) {
            const uint64_t digit = (uint64_t)(*d - '0');
            if (magnitude > (0x7FFFFFFFFFFFFFFFull - digit) / 10ull) { fits = false; break; }
            magnitude = magnitude * 10ull + digit;
        }
        if (fits) {
            *out = sys__json__zzprivate_cell(SYS__KIND__VALUE_INT, negative ? (uint64_t)0 - magnitude : magnitude);
            return true;
        }
    }
    const double value = strtod(digits, 0);
    uint64_t bits;
    memcpy(&bits, &value, sizeof bits);
    *out = sys__json__zzprivate_cell(SYS__KIND__VALUE_FLOAT, bits);
    return true;
}

/* A word at the reader — `true`, `false`, `null` — passed over: false where it is not that word. */
static __device__ inline bool sys__json__zzprivate_word(sys__json__reader* reader, const char* word) {
    uint64_t n = 0ull;
    while (word[n] != '\0') n += 1ull;
    if (reader->length - reader->at < n) return false;
    for (uint64_t i = 0ull; i < n; ++i) if (reader->bytes[reader->at + i] != (uint8_t)word[i]) return false;
    reader->at += n;
    return true;
}

static __device__ SYS__NOINLINE uint64_t sys__json__zzprivate_value(sys__json__reader* reader, sys__heap_node* out);

/* An object from its `{`: a sealed dictionary, a key the name it spells. */
static __device__ SYS__NOINLINE uint64_t sys__json__zzprivate_object(sys__json__reader* reader, sys__heap_node* out) {
    reader->at += 1ull;
    const uint64_t dictionary = sys__dictionary__create();
    if (dictionary == 0ull) return SYS__JSON__FAULT_TEXT;            /* the heap already raised */
    sys__json__zzprivate_space(reader);
    bool first = true;
    uint64_t fault_reason = 0ull;
    while (fault_reason == 0ull) {
        if (reader->at < reader->length && reader->bytes[reader->at] == '}' && first) { reader->at += 1ull; break; }
        uint64_t length = 0ull;
        uint8_t* text = sys__json__zzprivate_text(reader, &length);
        if (text == 0) { fault_reason = SYS__JSON__FAULT_TEXT; break; }
        uint64_t spelled = 0ull;
        const uint64_t symbol = sys__symbol__intern(text, length, &spelled);
        free(text);
        if (symbol == SYS__SYMBOL__NONE) { fault_reason = SYS__JSON__FAULT_TEXT; break; }
        sys__json__zzprivate_space(reader);
        if (reader->at >= reader->length || reader->bytes[reader->at] != ':') { fault_reason = SYS__JSON__FAULT_TEXT; break; }
        reader->at += 1ull;
        sys__heap_node value = sys__heap_node__nothing();
        fault_reason = sys__json__zzprivate_value(reader, &value);
        if (fault_reason != 0ull) break;
        const sys__heap_node key = sys__json__zzprivate_cell(SYS__KIND__QUOTED_NAME, symbol);
        const bool put = sys__dictionary__put(dictionary, &key, &value);
        sys__json__zzprivate_let_go(&value);                         /* the dictionary holds it now */
        if (!put) { fault_reason = SYS__JSON__FAULT_TEXT; break; }
        first = false;
        sys__json__zzprivate_space(reader);
        if (reader->at < reader->length && reader->bytes[reader->at] == ',') { reader->at += 1ull; sys__json__zzprivate_space(reader); continue; }
        if (reader->at < reader->length && reader->bytes[reader->at] == '}') { reader->at += 1ull; break; }
        fault_reason = SYS__JSON__FAULT_TEXT;
    }
    if (fault_reason != 0ull) { (void)sys__heap_object__release(dictionary); return fault_reason; }
    (void)sys__dictionary__seal(dictionary);
    *out = sys__heap_object__reference_to(dictionary);              /* the making's hold, handed over */
    return 0ull;
}

/* An array from its `[`: its values gathered in a list, then a node array of them; an empty one nothing. */
static __device__ SYS__NOINLINE uint64_t sys__json__zzprivate_array(sys__json__reader* reader, sys__heap_node* out) {
    reader->at += 1ull;
    const uint64_t list = sys__list__create();
    if (list == 0ull) return SYS__JSON__FAULT_TEXT;                  /* the heap already raised */
    uint64_t count = 0ull;
    sys__json__zzprivate_space(reader);
    uint64_t fault_reason = 0ull;
    if (reader->at < reader->length && reader->bytes[reader->at] == ']') {
        reader->at += 1ull;
    } else {
        while (fault_reason == 0ull) {
            sys__heap_node value = sys__heap_node__nothing();
            fault_reason = sys__json__zzprivate_value(reader, &value);
            if (fault_reason != 0ull) break;
            const bool kept = sys__sublist__append(list, &value);
            sys__json__zzprivate_let_go(&value);                     /* the list holds it now */
            if (!kept) { fault_reason = SYS__JSON__FAULT_TEXT; break; }
            count += 1ull;
            sys__json__zzprivate_space(reader);
            if (reader->at < reader->length && reader->bytes[reader->at] == ',') { reader->at += 1ull; continue; }
            if (reader->at < reader->length && reader->bytes[reader->at] == ']') { reader->at += 1ull; break; }
            fault_reason = SYS__JSON__FAULT_TEXT;
        }
    }
    uint64_t array = 0ull;
    if (fault_reason == 0ull && count > 0ull) {
        array = sys__node_array__create(count);
        for (uint64_t i = 0ull; array != 0ull && i < count; ++i) {
            const sys__heap_node value = sys__sublist__nth(list, i);
            if (!sys__node_array__set(array, i, &value)) { (void)sys__heap_object__release(array); array = 0ull; }
        }
        if (array == 0ull) fault_reason = SYS__JSON__FAULT_TEXT;
    }
    (void)sys__heap_object__release(list);                          /* the array holds its own */
    if (fault_reason != 0ull) return fault_reason;
    *out = array == 0ull ? sys__heap_node__nothing() : sys__heap_object__reference_to(array);
    return 0ull;
}

/* A value at the reader, spaces before it passed over: its fault word, 0 where it was read into `*out` (held where it is
 * an object). */
static __device__ SYS__NOINLINE uint64_t sys__json__zzprivate_value(sys__json__reader* reader, sys__heap_node* out) {
    sys__json__zzprivate_space(reader);
    if (reader->at >= reader->length) return SYS__JSON__FAULT_TEXT;
    const uint8_t byte = reader->bytes[reader->at];
    if (byte == '{' || byte == '[') {
        if (reader->depth >= SYS__JSON__DEPTH) return SYS__JSON__FAULT_DEEP;
        reader->depth += 1u;
        const uint64_t fault_reason = byte == '{' ? sys__json__zzprivate_object(reader, out) : sys__json__zzprivate_array(reader, out);
        reader->depth -= 1u;
        return fault_reason;
    }
    if (byte == '"') {
        uint64_t length = 0ull;
        uint8_t* text = sys__json__zzprivate_text(reader, &length);
        if (text == 0) return SYS__JSON__FAULT_TEXT;
        const uint64_t string = sys__string__create(text, length);
        free(text);
        if (string == 0ull) return SYS__JSON__FAULT_TEXT;            /* the making already raised */
        *out = sys__heap_object__reference_to(string);
        return 0ull;
    }
    if (byte == 't') { if (!sys__json__zzprivate_word(reader, "true"))  return SYS__JSON__FAULT_TEXT; *out = sys__opcodes__truth(true);  return 0ull; }
    if (byte == 'f') { if (!sys__json__zzprivate_word(reader, "false")) return SYS__JSON__FAULT_TEXT; *out = sys__opcodes__truth(false); return 0ull; }
    if (byte == 'n') { if (!sys__json__zzprivate_word(reader, "null"))  return SYS__JSON__FAULT_TEXT; *out = sys__heap_node__nothing(); return 0ull; }
    return sys__json__zzprivate_number(reader, out) ? 0ull : SYS__JSON__FAULT_TEXT;
}

/* A JSON text, `length` bytes, read into a value (▶ the head of this file): its fault word, 0 where it was read into `*out`
 * — held where it is an object, the caller's to give back. The whole text one value, spaces around it. */
static __device__ inline uint64_t sys__json__read(const uint8_t* bytes, uint64_t length, sys__heap_node* out) {
    sys__json__reader reader;
    reader.bytes = bytes; reader.length = length; reader.at = 0ull; reader.depth = 0u;
    sys__heap_node value = sys__heap_node__nothing();
    const uint64_t fault_reason = sys__json__zzprivate_value(&reader, &value);
    if (fault_reason != 0ull) return fault_reason;
    sys__json__zzprivate_space(&reader);
    if (reader.at != reader.length) { sys__json__zzprivate_let_go(&value); return SYS__JSON__FAULT_TEXT; }
    *out = value;
    return 0ull;
}

/* ══ A TEXT OF NAMES AND NUMBERS — an autotune's file (M5; the sheet §8b.3: *"underscore-joined names and numbers"*) ═════
 * `gemv_exact_7200_gemv_fastfloat_5100_cache_room_1073741824`: its words split at `_`, the words before a number joined
 * by `_` into the name the number is put under — a dictionary of ints, sealed, keyed as a JSON object's. A number is
 * digits, a minus before them where negative. A text ending in a name with no number, or a number with no name before
 * it, refused JSNW. ⛳ The one format a program writes without text literals: `sys__string__concatenate` of names and
 * ints makes it, and this reads it back. */
static __device__ inline uint64_t sys__json__words(const uint8_t* bytes, uint64_t length, sys__heap_node* out) {
    const uint64_t dictionary = sys__dictionary__create();
    if (dictionary == 0ull) return SYS__JSON__FAULT_WORDS;           /* the heap already raised */
    uint64_t at = 0ull, name_from = 0ull, name_to = 0ull, fault_reason = 0ull;
    bool named = false;
    while (fault_reason == 0ull && at < length) {
        uint64_t end = at;
        while (end < length && bytes[end] != '_') end += 1ull;
        const uint64_t digits_from = at < end && bytes[at] == '-' ? at + 1ull : at;
        bool number = digits_from < end;
        for (uint64_t i = digits_from; number && i < end; ++i) number = bytes[i] >= '0' && bytes[i] <= '9';
        if (!number) {
            if (at == end) { fault_reason = SYS__JSON__FAULT_WORDS; break; }          /* two `_` together, or one at an end */
            if (!named) name_from = at;
            name_to = end;
            named = true;
        } else {
            if (!named || end - digits_from > 18ull) { fault_reason = SYS__JSON__FAULT_WORDS; break; }
            uint64_t magnitude = 0ull;
            for (uint64_t i = digits_from; i < end; ++i) magnitude = magnitude * 10ull + (uint64_t)(bytes[i] - '0');
            const uint64_t symbol = sys__symbol__intern(bytes + name_from, name_to - name_from, 0);
            if (symbol == SYS__SYMBOL__NONE) { fault_reason = SYS__JSON__FAULT_WORDS; break; }
            const sys__heap_node key = sys__json__zzprivate_cell(SYS__KIND__QUOTED_NAME, symbol);
            const sys__heap_node value = sys__json__zzprivate_cell(SYS__KIND__VALUE_INT,
                                                                   digits_from != at ? (uint64_t)0 - magnitude : magnitude);
            if (!sys__dictionary__put(dictionary, &key, &value)) { fault_reason = SYS__JSON__FAULT_WORDS; break; }
            named = false;
        }
        at = end < length ? end + 1ull : end;
        if (end + 1ull == length) fault_reason = SYS__JSON__FAULT_WORDS;               /* a `_` at the end */
    }
    if (fault_reason == 0ull && named) fault_reason = SYS__JSON__FAULT_WORDS;
    if (fault_reason != 0ull) { (void)sys__heap_object__release(dictionary); return fault_reason; }
    (void)sys__dictionary__seal(dictionary);
    *out = sys__heap_object__reference_to(dictionary);
    return 0ull;
}

#endif /* SILVANN__PACKAGES_SYS_CPU_JSON_CUH */
