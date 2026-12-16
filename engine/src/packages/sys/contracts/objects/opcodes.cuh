#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_OPCODES_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_OPCODES_CUH

/* This file needs nothing: every name in it is its own. */
#define SYS__OPCODES__FAULT_ARITY 0x4F504341ull   /* "OPCA" — a form with the wrong number of arguments */
#define SYS__OPCODES__FAULT_TYPE  0x4F504354ull   /* "OPCT" — an argument that is not what the verb needs */
#define SYS__OPCODES__FAULT_ZERO_DIVISOR 0x4F50435Aull   /* "OPCZ" — a quotient or a remainder asked of a divisor of 0 */
#define SYS__OPCODES__FAULT_TEXT_LENGTH 0x4F50434Eull   /* "OPCN" — a text made longer than SYS__OPCODES__CONCATENATE_BYTES_MAX */
#define SYS__OPCODES__FAULT_NOT_LISTED  0x4F50434Cull   /* "OPCL" — a value the list it was looked for in does not hold */
#define SYS__OPCODES__CONCATENATE_BYTES_MAX 256ull      /* the longest string sys__string__concatenate makes           */

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_OPCODES_CUH */
