#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH

/* This file needs nothing: a macro body names nothing until something expands it.
 * The names a program writes for sys's numbers (▶ nn's, for a row's shape): the composer writes the number where a
 * program writes the name. ⚖ 2026-12-10 *"keep NMDT"*: the error's kind, so a program makes one —
 * `(sys__object__create sys__error code)` raises the code and answers the error, as nn's generics refuse a pair. */
#define sys__LANGUAGE_CONTRACT__CONSTANTS(X, PKG)                                                    \
    X(PKG, "sys__error", SYS__KIND__ERROR)

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_MACROS_LANGUAGE_CONTRACT__CONSTANTS_CUH */
