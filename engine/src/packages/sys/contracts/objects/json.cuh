#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_JSON_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_JSON_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */

/* A JSON text read into the language's values (▶ cpu/json.cuh): the subject's fault words, `JSN`. */
#define SYS__JSON__FAULT_TEXT   0x4A534E54ull   /* "JSNT" — a Text that is not JSON                              */
#define SYS__JSON__FAULT_DEEP   0x4A534E44ull   /* "JSND" — objects and arrays nested Deeper than SYS__JSON__DEPTH */
#define SYS__JSON__FAULT_WORDS  0x4A534E57ull   /* "JSNW" — a text of Words that is not names and numbers in turn  */

/* How deep objects and arrays may nest: a model's config nests three or four deep. */
#define SYS__JSON__DEPTH 64u

/* The most bytes `sys__file__read_text` reads into one string: one string's room. */
#define SYS__JSON__TEXT_BYTES_MAX SYS__STRING__BYTES_MAX

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_JSON_CUH */
