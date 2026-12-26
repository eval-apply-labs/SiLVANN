#ifndef SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_MEMORY_CUH
#define SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_MEMORY_CUH

/* What this file needs, named where a reader — and an editor — can follow it. */
#include "memory_bounds.cuh"   /* the word a span that leaves its region is refused with */

/* ══ A REGION — MEMORY OUTSIDE THE HEAP, NAMED BY A NODE IN IT (NN-294, v4 part 3) ════════════════════════════════════
 * ⚖ 2026-12-22 *"a verb that asks to allocate memory, turning it into a heap node too"* · *"we can make the error ourselves
 * in c, "MOOB" memory out of bounds, so those writing lisp cannot read the private memory of another virtual memory
 * node"*. The heap stays one pool sized at the boot; everything larger lives in regions, and only the region's node is in
 * the heap (▶ src/docs/design/the_heap.md ⑧, src/docs/design/v4_part3_starting_sheet.md §1, §7).
 *   A region is reserved within the budget the host's start bound for its class and worker (`sys__memory__reserve`), or
 * maps a file's span (`sys__file__map`), or is carved from another (`sys__memory__carve`): a child holds its parent, so
 * the parent's memory outlives every child. Its address never reaches a program as a number: a verb reads a region's
 * span through the region itself, and a span that leaves it is refused with MOOB. The last hold going gives the memory
 * back — a reservation's bytes return to `sys__memory__available`.
 *
 * The node's body, one node of six words, and a node after it holding the carve's cursor: */
#define SYS__MEMORY__BASE      0u   /* args[0]: where its bytes start — never handed to a program                        */
#define SYS__MEMORY__EXTENT     1u   /* args[1]: how many                                                                  */
#define SYS__MEMORY__PARENT    2u   /* args[2]: the region it was carved from, held, or 0 for one that owns its memory    */
#define SYS__MEMORY__OWNER     3u   /* args[3]: the owner it belongs to — 0 for what every owner shares (R3 names them)   */
#define SYS__MEMORY__TRAITS    4u   /* args[4]: its class, its worker, its options and its states (▶ the fields below)    */
#define SYS__MEMORY__RECORD    5u   /* args[5]: the mapping a reservation or a file's map holds, or 0 for a child         */
#define SYS__MEMORY__CURSOR    0u   /* the next node's args[0]: how far into the region carving has reached (▶ below)     */
#define SYS__MEMORY__NODES     3u   /* the head, the node holding the words above, and the cursor's                      */

/* ⭐ A CARVE ASKS FOR A SIZE, NEVER FOR A PLACE (⚖ 2026-12-23 *"you never ask for a specific address, you ask for memory and
 * a size and the engine gives it to you. the alignment does not suffer, because it is always aligned at the start. you
 * should not know what is the memory address you are getting, just that it is a memory address of size x."*): a region
 * hands out its next free span, from its cursor, as a bump allocator does — each span starting on the region's carve
 * alignment (`SYS__MEMORY__CARVE_ALIGNMENT`, or a card's own where larger), its bytes rounded up to it (the last span
 * no further than the region's end). A span is never handed back: the region's memory goes when the region and every
 * child have gone. A file's map is not carved — its spans are where the file holds them, named by `sys__file__map`'s
 * offset (and a view's). */
#define SYS__MEMORY__CARVE_ALIGNMENT 256u

/* The traits word: the class in its low byte, the worker in the next two, the options a reservation was asked with in
 * the next two, and the states above them. */
#define SYS__MEMORY__TRAITS_OF(class_, worker, options) \
    (((uint64_t)(class_) & 0xFFull) | (((uint64_t)(worker) & 0xFFFFull) << 8) | (((uint64_t)(options) & 0xFFFFull) << 24))
#define SYS__MEMORY__CLASS_OF(traits)    ((uint64_t)(traits) & 0xFFull)
#define SYS__MEMORY__WORKER_OF(traits)   (((uint64_t)(traits) >> 8) & 0xFFFFull)
#define SYS__MEMORY__OPTIONS_OF(traits)  (((uint64_t)(traits) >> 24) & 0xFFFFull)
#define SYS__MEMORY__LOCKED              (1ull << 40)   /* its pages held in RAM (`sys__memory__lock`)                   */
/* A card's memory and a registered region carry two more: the alignment a carve rounds to, its power of two, in bits 41-47,
 * and the family whose doors made it in bits 48-57 — the worker is that family's device. */
#define SYS__MEMORY__PLACED(family, alignment_shift) \
    ((((uint64_t)(alignment_shift) & 0x7Full) << 41) | (((uint64_t)(family) & 0x3FFull) << 48))
#define SYS__MEMORY__ALIGNMENT_SHIFT_OF(traits)  (((uint64_t)(traits) >> 41) & 0x7Full)
#define SYS__MEMORY__FAMILY_OF(traits)           (((uint64_t)(traits) >> 48) & 0x3FFull)

/* The classes. A card's memory is its family's to allocate (the door `sys__memory__card_room` says what the card has and
 * how a region of it is laid out; the processors' families answer none: MECL), and a host region registered with a card
 * is the card's view of it (`sys__memory__register`) — or host RAM the card's family allocated mapped, reserved with the
 * class (`sys__memory__reserve sys__memory__class__registered card bytes 0`), charged to the host's RAM. */
#define SYS__MEMORY__CLASS_HOST_RAM     1u   /* the host's RAM, its worker a NUMA node                                   */
#define SYS__MEMORY__CLASS_FILE         2u   /* a file's span, mapped; its worker the node it was asked on               */
#define SYS__MEMORY__CLASS_CARD         3u   /* a card's memory, its worker the card (its family's device)               */
#define SYS__MEMORY__CLASS_REGISTERED   4u   /* host RAM a card reaches directly, its worker the card                    */
#define SYS__MEMORY__CLASSES            5u

/* The workers a class may have a budget for: the NUMA nodes of a host, the cards of a machine. */
#define SYS__MEMORY__WORKERS_MAX        16u

/* A reservation's options, a bit each: its pages spread over every node rather than bound to its worker's, and huge
 * pages asked for. */
#define SYS__MEMORY__OPTION_INTERLEAVE  1u
#define SYS__MEMORY__OPTION_HUGE_PAGES  2u
#define SYS__MEMORY__OPTIONS_KNOWN      3u

/* The setting a host's start binds a budget with, in `boot_commands`: `sys__memory__host_ram_<worker>__bytes:<bytes>`
 * for each NUMA node it measured. A machine booted without them has no budget, and every reservation is refused (MENR). */
#define SYS__MEMORY__KEY_HOST_RAM_PREFIX  "sys__memory__host_ram_"
#define SYS__MEMORY__KEY_TAIL_BYTES       "__bytes"
/* And a card's: `sys__memory__card_<card>__bytes:<bytes>`, what the start measured free on the card (the chosen card
 * family's device), less its margin. */
#define SYS__MEMORY__KEY_CARD_PREFIX      "sys__memory__card_"

/* ⭐ A CARD'S REGION (▶ the starting sheet §4): the family allocates it in PIECES of at most the largest one allocation the
 * card takes (OpenCL's `CL_DEVICE_MAX_MEM_ALLOC_SIZE`; HIP's and CUDA's the whole card), each a whole number of the
 * region's alignment, which is 256 bytes at least (and OpenCL's `CL_DEVICE_MEM_BASE_ADDR_ALIGN`); a carve starts on the
 * alignment, rounds its bytes up to it, and never straddles two pieces: one that does not fit what is left of a piece
 * starts at the next. */
#define SYS__MEMORY__CARD_ALIGNMENT_LEAST 256u
#define SYS__MEMORY__PIECES_MAX           64u

#define SYS__MEMORY__FAULT_NOT_RESERVED  0x4D454E52ull   /* "MENR" — over the budget, or the system refused the memory   */
#define SYS__MEMORY__FAULT_CLASS         0x4D45434Cull   /* "MECL" — a class this build does not reserve, or no budget's  */
#define SYS__MEMORY__FAULT_NOT_LOCKED    0x4D454E4Cull   /* "MENL" — the system would not hold the pages (RLIMIT_MEMLOCK) */
#define SYS__MEMORY__FAULT_NOT_REGION    0x4D454E4Full   /* "MENO" — no region where a memory word reads one             */
#define SYS__MEMORY__FAULT_FULL          0x4D454655ull   /* "MEFU" — a carve past what is left of its region             */

#endif /* SILVANN__PACKAGES_SYS_CONTRACTS_OBJECTS_MEMORY_CUH */
