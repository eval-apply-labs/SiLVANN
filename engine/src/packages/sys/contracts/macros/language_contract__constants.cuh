#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH

/* This file needs nothing: a macro body names nothing until something expands it.
 * The names a program writes for sys's numbers (▶ nn's, for a row's shape): the composer writes the number where a
 * program writes the name. ⚖ 2026-12-10 *"keep NMDT"*: the error's kind, so a program makes one —
 * `(sys__object__create sys__error code)` raises the code and answers the error, as nn's generics refuse a pair. */
#define sys__LANGUAGE_CONTRACT__CONSTANTS(X, PKG)                                                    \
    X(PKG, "sys__error", SYS__KIND__ERROR)                                                         \
    /* ⚖ 2026-12-23 a node array's kind, so a program makes one of a length — `(sys__object__create sys__node_array n)` —  */ \
    /* a table a model's program fills at its load (▶ lisp/mistral3_load.lisp)                                          */ \
    X(PKG, "sys__node_array", SYS__KIND__NODE_ARRAY)                                               \
    /* A region's classes, a reservation's options, and the memory words' fault words (▶ objects/memory.cuh) */ \
    X(PKG, "sys__memory__class__host_ram",     SYS__MEMORY__CLASS_HOST_RAM)                        \
    X(PKG, "sys__memory__class__file",         SYS__MEMORY__CLASS_FILE)                            \
    X(PKG, "sys__memory__class__card",         SYS__MEMORY__CLASS_CARD)                            \
    X(PKG, "sys__memory__class__registered",   SYS__MEMORY__CLASS_REGISTERED)                      \
    X(PKG, "sys__memory__option__interleave",  SYS__MEMORY__OPTION_INTERLEAVE)                     \
    X(PKG, "sys__memory__option__huge_pages",  SYS__MEMORY__OPTION_HUGE_PAGES)                     \
    X(PKG, "sys__memory__fault__not_reserved", SYS__MEMORY__FAULT_NOT_RESERVED)                    \
    X(PKG, "sys__memory_bounds__fault__out_of_bounds", SYS__MEMORY_BOUNDS__FAULT_OUT_OF_BOUNDS)                  \
    X(PKG, "sys__memory__fault__class",        SYS__MEMORY__FAULT_CLASS)                           \
    X(PKG, "sys__memory__fault__not_locked",   SYS__MEMORY__FAULT_NOT_LOCKED)                      \
    X(PKG, "sys__memory__fault__not_region",   SYS__MEMORY__FAULT_NOT_REGION) \
    X(PKG, "sys__memory__fault__full",         SYS__MEMORY__FAULT_FULL)                            \
    X(PKG, "sys__error__fault__refused",       SYS__ERROR__FAULT_REFUSED)                          \
    X(PKG, "sys__file__fault__read",           SYS__FILE__FAULT_READ)                              \
    X(PKG, "sys__file__fault__write",          SYS__FILE__FAULT_WRITE)                             \
    X(PKG, "sys__file__fault__fenced",         SYS__FILE__FAULT_FENCED)                            \
    X(PKG, "sys__string__fault__no_verb",      SYS__STRING__FAULT_NO_VERB)                         \
    X(PKG, "sys__json__fault__text",           SYS__JSON__FAULT_TEXT)                              \
    X(PKG, "sys__json__fault__deep",           SYS__JSON__FAULT_DEEP)                              \
    X(PKG, "sys__json__fault__words",          SYS__JSON__FAULT_WORDS)

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH */
