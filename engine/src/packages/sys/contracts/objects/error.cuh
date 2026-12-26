#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_ERROR_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_ERROR_CUH

/* This file needs nothing: every name in it is its own. */
#define SYS__ERROR__CODE  0u   /* args[0] of the payload node: the fault word this was raised with */
#define SYS__ERROR__TEXT  1u   /* args[1]: a sentence the host prints with it, a string held — or 0 (`sys__error__refuse`) */
#define SYS__ERROR__FAULT_NO_CODE 0x45524E43ull /* "ERNC" — handed no parameter node to build one from */
#define SYS__ERROR__FAULT_REFUSED 0x45525246ull /* "ERRF" — a program refused, in its own sentence (`sys__error__refuse`) */

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_ERROR_CUH */
