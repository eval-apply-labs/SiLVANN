#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_ATTENTION__ABI__HEADER_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_ATTENTION__ABI__HEADER_CUH
/* RoPE and attention in the ruled shape. ▶ `vector__abi__header.cuh`. */
static sys__heap_node nn_abi__vector__rotate_halves(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__vector__attention_decode(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__rotate_halves);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_decode);
static sys__heap_node nn_abi__vector__rope_angles(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__rope_angles);
static sys__heap_node nn_abi__vector__rotate_adjacent_pairs(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__rotate_adjacent_pairs);
static sys__heap_node nn_abi__matrix__rotate_adjacent_pairs(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__rotate_adjacent_pairs);
static sys__heap_node nn_abi__matrix__attention_absorb(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__attention_absorb);
static sys__heap_node nn_abi__matrix__attention_expand(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__attention_expand);
static sys__heap_node nn_abi__matrix__copy_rows(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__copy_rows);
static sys__heap_node nn_abi__vector__attention_softmax_sink(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__vector__attention_score(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__vector__attention_mix(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__vector__attention_states(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_softmax_sink);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_score);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_mix);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_states);
static sys__heap_node nn_abi__vector__attention_residual(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__vector__attention_merge(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
static sys__heap_node nn_abi__vector__attention_finish(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_residual);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_merge);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_finish);
static sys__heap_node nn_abi__vector__attention_residual_tq(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_residual_tq);
static sys__heap_node nn_abi__vector__attention_absorb(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_absorb);
static sys__heap_node nn_abi__vector__attention_expand(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__vector__attention_expand);
static sys__heap_node nn_abi__matrix__attention_layer(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx);
SYS__ENGINE__ABI__ENTRY_DECLARE(nn_abi__matrix__attention_layer);

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_ATTENTION__ABI__HEADER_CUH */
