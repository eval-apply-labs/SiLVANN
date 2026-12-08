#ifndef SILVANN__PACKAGES_SYS_CPU_OPCODES_OPCODES_ABI__HEADER_CUH
#define SILVANN__PACKAGES_SYS_CPU_OPCODES_OPCODES_ABI__HEADER_CUH
#include "../heap_node__header.cuh"   /* the node every value in this language is made of */
/* Declarations for the converted `sys` verbs' adapters. ▶ `opcodes_abi.cuh` for the bodies.
 * ⛔ THE SPLIT IS REQUIRED, NOT TIDY: the dispatch switch is expanded inside `heap_object__impl.cuh`,
 * which the registry includes before these bodies, so a definition alone is "use of undeclared
 * identifier" at a line in another file. Every verb in this tree is declared for the same reason. */
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__eq);

/* The twelve arithmetic verbs' adapters. */
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__int__add);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__float__add);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__int__subtract);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__float__subtract);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__int__less_than);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__float__less_than);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__add);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__subtract);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__less_than);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__int__multiply);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__float__multiply);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__multiply);

/* The object verbs and the register's two doors. */
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__list__clone);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__object__type);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__object__create);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__system_register__get);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__system_register__set);

/* A scope placed by hand, and the branch. */
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__bindings__add);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__if);

/* The last nine. */
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__bindings__viewonly);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__bindings__set);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__bindings__define);
static __device__ SYS__NOINLINE void sys_abi__worker__wait_idle(sys__heap_node* base, uint64_t form);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__worker__wait_idle);
static __device__ SYS__NOINLINE void sys_abi__answer__wait(sys__heap_node* base, uint64_t form);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__answer__wait);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__answer__ready);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__dictionary__put);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__dictionary__get);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__dictionary__remove);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__node_array__get);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__node_array__set);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__file__open);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__file__close);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__worker__id);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__garbage_collection__manual);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__garbage_collection__collect);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__list__shared_append);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__list__shared_take);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__list__shared_length);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__scheduler__continue);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__scheduler__continue_on);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__scheduler__pid);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__scheduler__kill);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__scheduler__preemptive);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__scheduler__stop);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__scheduler__stopped);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__scheduler__add);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__pinned_ram_pad__open);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__pinned_ram_pad__move);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__pinned_ram_pad__close);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__unquote);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__funcall);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__package__has);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__bindings__has);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__verb__has);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__string__concatenate);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__string__to_name);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__list__position);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__package__init);
SYS__ENGINE__ABI__ENTRY_DECLARE(sys_abi__defun);

#endif /* SILVANN__PACKAGES_SYS_CPU_OPCODES_OPCODES_ABI__HEADER_CUH */
