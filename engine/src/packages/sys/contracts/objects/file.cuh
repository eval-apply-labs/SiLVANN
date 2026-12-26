#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_FILE_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_FILE_CUH

/* This file needs nothing: every name in it is its own. */
#define SYS__FILE__FAULT_OPEN 0x53464F50ull   /* "SFOP" — the file would not open for reading */
#define SYS__FILE__FAULT_READ 0x53465244ull   /* "SFRD" — a span the file has not, or a read the system refused */
#define SYS__FILE__FAULT_WRITE 0x53465752ull  /* "SFWR" — the file would not be written */
#define SYS__FILE__FAULT_FENCED 0x5346464Eull /* "SFFN" — a write outside every folder the boot named */

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_FILE_CUH */
