#ifndef SILVANN__PACKAGES_NN_CPU_OPCODES_KV_CACHE__ABI_CUH
#define SILVANN__PACKAGES_NN_CPU_OPCODES_KV_CACHE__ABI_CUH

/* ══ ⭐ THE KV CACHE THAT OWNS ITS LENGTH — `nn__kv_cache` and its heads' views (v4 part 2, block 4) ═══════════════════════
 * ▶ `contracts/objects/kv_cache.cuh` for the object. A program makes a layer's tiers once, at load, each a cache: the sink,
 * the hot ring, the warm ring, the cold tier — or any split its config takes. A position is written into one by
 * `nn__kv_cache__write`; a full ring gives its oldest row to the next by `nn__kv_cache__spill` before it is written over; a
 * prompt's rows written by another verb are counted by `nn__kv_cache__hold`. The cache's length is then what every reader
 * takes: `nn__kv_cache__length` for a verb that takes a count, and the views (`nn__kv_cache__keys`, `nn__kv_cache__values`)
 * for a list of products, whose bodies read it on the worker. */

/* The words of a cache: `object` the node after its head (the first of its three). */
static inline uint64_t nn__kv_cache__zzpackage_word(const sys__heap_node* object, uint32_t word) {
    return object[NN__KV_CACHE__WORD_NODE(word) - 1u].args[NN__KV_CACHE__WORD_ARG(word)];
}
static inline void nn__kv_cache__zzprivate_set(sys__heap_node* object, uint32_t word, uint64_t value) {
    object[NN__KV_CACHE__WORD_NODE(word) - 1u].args[NN__KV_CACHE__WORD_ARG(word)] = value;
}

/* The cache an operand names (the node after its head), or 0. */
static inline sys__heap_node* nn__kv_cache__zzpackage_of(const sys__heap_node* operand) {
    if (operand->dtype != SYS__KIND__OBJECT_REFERENCE || operand->args[0] == 0ull) return 0;
    sys__heap_node* object = sys__heap__object_full_address(operand->args[0]);
    return (object != 0 && sys__heap_object__is_type(object, NN__KIND__KV_CACHE)) ? object : 0;
}
/* The head's view an operand names (the node after its head), or 0. */
static inline sys__heap_node* nn__kv_cache__zzpackage_view_of(const sys__heap_node* operand) {
    if (operand->dtype != SYS__KIND__OBJECT_REFERENCE || operand->args[0] == 0ull) return 0;
    sys__heap_node* object = sys__heap__object_full_address(operand->args[0]);
    return (object != 0 && sys__heap_object__is_type(object, NN__KIND__KV_CACHE_VIEW)) ? object : 0;
}

/* A row's bytes in a cache of `format`: `head_dimension` halves, or a TurboQuant row's codes. */
static inline uint64_t nn__kv_cache__zzpackage_row_bytes(uint64_t format, uint64_t head_dimension) {
    if (format == NN__DATATYPE_TQ8) return nn__turboquant__row_bytes(8ull, head_dimension);
    if (format == NN__DATATYPE_TQ4) return nn__turboquant__row_bytes(4ull, head_dimension);
    return 2ull * head_dimension;
}
/* The bits a TurboQuant cache's codes have, 16 for halves. */
static inline uint64_t nn__kv_cache__zzprivate_bits(uint64_t format) {
    return format == NN__DATATYPE_TQ8 ? 8ull : format == NN__DATATYPE_TQ4 ? 4ull : 16ull;
}
/* The positions a cache holds: its count, up to its capacity. */
static inline uint64_t nn__kv_cache__zzpackage_length(const sys__heap_node* cache) {
    const uint64_t count = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__COUNT), capacity = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__CAPACITY);
    return count < capacity ? count : capacity;
}

static __device__ SYS__NOINLINE void nn__kv_cache__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack) {
    if (head == 0) return;
    sys__heap_node* object = head + 1;
    const uint64_t length_at = nn__kv_cache__zzpackage_word(object, NN__KV_CACHE__LENGTH_AT);
    const sys__silicon_family__id family = (sys__silicon_family__id)nn__kv_cache__zzpackage_word(object, NN__KV_CACHE__FAMILY);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__LENGTH_AT, 0ull);   /* ⛳ cleared first: a hook must not give twice */
    if (length_at != 0ull) {
        (void)sys__device__completed(family);                                /* no launch still reads it */
        sys__memory__free(family, (void*)(uintptr_t)length_at);
    }
    const uint32_t held[4] = { NN__KV_CACHE__HELD_KEYS, NN__KV_CACHE__HELD_VALUES, NN__KV_CACHE__HELD_KEY_SCALES, NN__KV_CACHE__HELD_VALUE_SCALES };
    for (unsigned i = 0u; i < 4u; ++i) {
        const uint64_t plane = nn__kv_cache__zzpackage_word(object, held[i]);
        nn__kv_cache__zzprivate_set(object, held[i], 0ull);
        if (plane != 0ull) { sys__heap_node reference = sys__heap_object__reference_to(plane); sys__stack__transfer(releaser_stack, &reference); }
    }
}
static __device__ SYS__NOINLINE void nn__kv_cache_view__zzpackage_release_internal(sys__heap_node* head, uint64_t* releaser_stack) {
    if (head == 0) return;
    const uint64_t cache = head[1].args[NN__KV_CACHE_VIEW__CACHE];
    head[1].args[NN__KV_CACHE_VIEW__CACHE] = 0ull;
    if (cache != 0ull) { sys__heap_node reference = sys__heap_object__reference_to(cache); sys__stack__transfer(releaser_stack, &reference); }
}

/* An integer as a value. */
static inline sys__heap_node nn__kv_cache__zzprivate_integer(uint64_t v) {
    sys__heap_node cell = sys__heap_node__nothing();
    cell.dtype = SYS__KIND__VALUE_INT; cell.num_args = 0u; cell.op_code = 0ull;
    cell.args[0] = v;
    return cell;
}

/* The cache an operand names, made on the worker computing now, or 0. */
static inline sys__heap_node* nn__kv_cache__zzprivate_mine(const sys__heap_node* operand) {
    sys__heap_node* cache = nn__kv_cache__zzpackage_of(operand);
    if (cache == 0 || nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__OWNER) != (uint64_t)sys__silicon__worker() + 1ull) return 0;
    return cache;
}

/* ⭐ THE LENGTH STORED WHERE THE WORKER READS IT, in the worker's order, where it has moved since it was last: the write door
 *   with no rows — called by a list of products that reads the cache, before it runs (▶ `nn__products__run`). */
static inline void nn__kv_cache__zzpackage_publish(const nn__dispatcher* nn, sys__heap_node* cache) {
    const uint64_t length = nn__kv_cache__zzpackage_length(cache);
    if (nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__STORED) == length) return;
    nn->nn__kv_cache__write(0, 0, 0, 0, 0ull, (uint64_t*)(uintptr_t)nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__LENGTH_AT), length);
    nn__kv_cache__zzprivate_set(cache, NN__KV_CACHE__STORED, length);
}

/* `(nn__kv_cache__create keys values key_scales value_scales format capacity key_value_heads head_dimension ring)` — a cache
 * over its planes, holding none of its positions yet: `format` `nn__matrix__datatype__fp16`, `…__tq8` or `…__tq4`; `keys` and
 * `values` `capacity · key_value_heads` rows each (halves, or a TurboQuant row's codes), and for TurboQuant `key_scales` and
 * `value_scales` a half a row (0 for halves); `ring` 1 for a ring, 0 for a cache that refuses a position past its capacity.
 * Its length's word is had on the worker computing now. Answers the cache. Refused: another format or a head no rotation
 * block takes (NKSH), a plane too small (NPBN), the worker's memory short (NPND). */
static sys__heap_node nn_abi__kv_cache__create(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 9u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    for (unsigned i = 4u; i < 9u; ++i)
        if (argv[i].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t format = argv[4].args[0], capacity = argv[5].args[0], heads = argv[6].args[0], head_dimension = argv[7].args[0];
    const uint64_t ring = argv[8].args[0];
    const bool coded = format == NN__DATATYPE_TQ8 || format == NN__DATATYPE_TQ4;
    if ((format != NN__DATATYPE_FP16 && !coded) || ring > 1ull || heads == 0ull || heads > 4096ull || head_dimension == 0ull
        || head_dimension > 4096ull || (coded && head_dimension % 32ull != 0ull) || capacity > (1ull << 32))
        return sys__engine__abi__error(NN__KV_CACHE__FAULT_SHAPE);
    uint64_t at[4] = {0}, room[4] = {0};
    for (unsigned i = 0u; i < 4u; ++i) {
        if (i >= 2u && !coded) continue;
        if (!nn__primitives__room(&argv[i], &at[i], &room[i])) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    }
    const uint64_t rows = capacity * heads, row_bytes = nn__kv_cache__zzpackage_row_bytes(format, head_dimension);
    if ((row_bytes != 0ull && rows > room[0] / row_bytes) || (row_bytes != 0ull && rows > room[1] / row_bytes)
        || (coded && (rows > room[2] / 2ull || rows > room[3] / 2ull)))
        return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    void* word = 0;
    if (!sys__memory__allocate(ctx->family, &word, 16u)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    sys__heap_node* made = sys__heap__make(NN__KIND__KV_CACHE);
    if (made == 0) { sys__memory__free(ctx->family, word); return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE); }
    sys__heap_node* object = made + 1;
    for (unsigned n = 0u; n + 1u < NN__KV_CACHE__NODES; ++n) {
        object[n] = sys__heap_node__nothing();
        object[n].dtype = SYS__KIND__VALUE_INT; object[n].num_args = 0u; object[n].op_code = 0ull;
    }
    const uint32_t places[4] = { NN__KV_CACHE__PLANE_KEYS, NN__KV_CACHE__PLANE_VALUES, NN__KV_CACHE__PLANE_KEY_SCALES, NN__KV_CACHE__PLANE_VALUE_SCALES };
    const uint32_t holds[4] = { NN__KV_CACHE__HELD_KEYS, NN__KV_CACHE__HELD_VALUES, NN__KV_CACHE__HELD_KEY_SCALES, NN__KV_CACHE__HELD_VALUE_SCALES };
    for (unsigned i = 0u; i < 4u; ++i) {
        nn__kv_cache__zzprivate_set(object, places[i], at[i]);
        if (at[i] != 0ull && argv[i].dtype == SYS__KIND__OBJECT_REFERENCE && argv[i].args[0] != 0ull) {
            (void)sys__heap_object__retain(argv[i].args[0]);                /* the cache's hold on its plane */
            nn__kv_cache__zzprivate_set(object, holds[i], argv[i].args[0]);
        }
    }
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__FORMAT, format);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__CAPACITY, capacity);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__HEADS, heads);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__HEAD_DIM, head_dimension);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__RING, ring);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__COUNT, 0ull);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__LENGTH_AT, (uint64_t)(uintptr_t)word);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__FAMILY, (uint64_t)ctx->family);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__OWNER, (uint64_t)sys__silicon__worker() + 1ull);
    nn__kv_cache__zzprivate_set(object, NN__KV_CACHE__STORED, ~0ull);
    return sys__heap_object__reference_to(sys__heap__offset(object));   /* the making's hold, the verb's to answer */
}

/* `(nn__kv_cache__length cache)` — the positions the cache holds, an integer: its count, up to its capacity. */
static sys__heap_node nn_abi__kv_cache__length(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const sys__heap_node* cache = nn__kv_cache__zzpackage_of(&argv[0]);
    if (cache == 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return nn__kv_cache__zzprivate_integer(nn__kv_cache__zzpackage_length(cache));
}

/* `(nn__kv_cache__full cache)` — true when the cache holds as many positions as it can: a ring's next write takes the place
 * of its oldest, and a cache that is no ring takes no more. */
static sys__heap_node nn_abi__kv_cache__full(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    if (argc != 1u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    const sys__heap_node* cache = nn__kv_cache__zzpackage_of(&argv[0]);
    if (cache == 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    return sys__opcodes__truth(nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__COUNT) >= nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__CAPACITY));
}

/* The next position's slot, the length after it is written, and whether the cache takes it: 0, or the refusal (NKFU). */
static inline uint64_t nn__kv_cache__zzprivate_next(const sys__heap_node* cache, uint64_t* slot) {
    const uint64_t count = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__COUNT), capacity = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__CAPACITY);
    if (capacity == 0ull || (count >= capacity && nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__RING) == 0ull)) return NN__KV_CACHE__FAULT_FULL;
    *slot = count % capacity;
    return 0ull;
}

/* A position's key and value rows — `key` and `value`, `key_value_heads · head_dimension` halves each at `key_at` and
 * `value_at` — written into the cache's next slot in its format and counted: halves turned into the cache's basis there by
 * the rotation's blocks a head wide (`signs_at`, nn's `hadamard_blocks`) or, with no signs, copied as they are, both rows in
 * one launch; TurboQuant rows encoded by nn's encoder (`nn__matrix__convert_tqfp16_tq`), a head a row. The worker's
 * length word is left to the lists that read it. */
static inline uint64_t nn__kv_cache__zzprivate_write(const nn__dispatcher* nn, sys__heap_node* cache, uint64_t key_at, uint64_t value_at,
                                                    uint64_t signs_at, unsigned int* fault_word) {
    uint64_t slot = 0ull;
    const uint64_t fault_reason = nn__kv_cache__zzprivate_next(cache, &slot);
    if (fault_reason != 0ull) return fault_reason;
    const uint64_t format = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__FORMAT), heads = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__HEADS);
    const uint64_t head_dimension = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__HEAD_DIM);
    const uint64_t row = heads * nn__kv_cache__zzpackage_row_bytes(format, head_dimension);
    nn__kv_cache__zzprivate_set(cache, NN__KV_CACHE__COUNT, nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__COUNT) + 1ull);
    if (format == NN__DATATYPE_FP16) {
        const uint64_t keys_row = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__PLANE_KEYS) + slot * row;
        const uint64_t values_row = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__PLANE_VALUES) + slot * row;
        if (signs_at != 0ull) {
            nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)keys_row, (const uint16_t*)(uintptr_t)key_at, (const uint16_t*)(uintptr_t)signs_at,
                                            heads * head_dimension, head_dimension, 0ull, fault_word);
            nn->nn__vector__hadamard_blocks((uint16_t*)(uintptr_t)values_row, (const uint16_t*)(uintptr_t)value_at, (const uint16_t*)(uintptr_t)signs_at,
                                            heads * head_dimension, head_dimension, 0ull, fault_word);
        } else nn->nn__kv_cache__write((uint16_t*)(uintptr_t)keys_row, (uint16_t*)(uintptr_t)values_row, (const uint16_t*)(uintptr_t)key_at,
                                       (const uint16_t*)(uintptr_t)value_at, heads * head_dimension, 0, 0ull);
        return 0ull;
    }
    const uint64_t bits = nn__kv_cache__zzprivate_bits(format);
    nn->nn__matrix__convert_tqfp16_tq((uint8_t*)(uintptr_t)(nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__PLANE_KEYS) + slot * row),
                                      (uint16_t*)(uintptr_t)(nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__PLANE_KEY_SCALES) + 2ull * slot * heads),
                                      (const uint16_t*)(uintptr_t)key_at, heads, head_dimension, bits, fault_word);
    nn->nn__matrix__convert_tqfp16_tq((uint8_t*)(uintptr_t)(nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__PLANE_VALUES) + slot * row),
                                      (uint16_t*)(uintptr_t)(nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__PLANE_VALUE_SCALES) + 2ull * slot * heads),
                                      (const uint16_t*)(uintptr_t)value_at, heads, head_dimension, bits, fault_word);
    return 0ull;
}

/* A row operand of `halves` halves: its address, or 0 where it is no vector that long. */
static inline uint64_t nn__kv_cache__zzprivate_row(const sys__heap_node* operand, uint64_t halves) {
    uint64_t at = 0ull, room = 0ull;
    if (!nn__primitives__room(operand, &at, &room) || !nn__primitives__fits(halves, room)) return 0ull;
    return at;
}

/* `(nn__kv_cache__write cache key value [signs])` — a position's key and value, `key_value_heads · head_dimension` halves
 * each, into the cache's next slot (a ring's oldest at its capacity) in its format; the cache then holds one more, up to its
 * capacity. With `signs` (a halves cache's) the rows are turned into the cache's basis as they are written — each head
 * rotated by the blocks `nn__hadamard__blocks` turns, `head_dimension` signs — else they are in it already. Answers the
 * cache. Refused: another worker's cache or no cache (OPCT), rows or signs too short (NPBN), signs for a TurboQuant cache
 * (NKSH), a cache that is no ring at its capacity (NKFU). */
static sys__heap_node nn_abi__kv_cache__write(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u && argc != 4u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    sys__heap_node* cache = nn__kv_cache__zzprivate_mine(&argv[0]);
    if (cache == 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t halves = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__HEADS) * nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__HEAD_DIM);
    const uint64_t key_at = nn__kv_cache__zzprivate_row(&argv[1], halves), value_at = nn__kv_cache__zzprivate_row(&argv[2], halves);
    if (key_at == 0ull || value_at == 0ull) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    uint64_t signs_at = 0ull;
    if (argc == 4u) {
        if (nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__FORMAT) != NN__DATATYPE_FP16) return sys__engine__abi__error(NN__KV_CACHE__FAULT_SHAPE);
        signs_at = nn__kv_cache__zzprivate_row(&argv[3], nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__HEAD_DIM));
        if (signs_at == 0ull) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    }
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t fault_reason = nn__kv_cache__zzprivate_write(nn, cache, key_at, value_at, signs_at, ctx->fault_word);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return nn_abi__answer__operand(&argv[0]);
}

/* `(nn__kv_cache__spill from to scratch)` — the oldest position of `from`, a full ring — the row its next write takes —
 * written into `to` as `nn__kv_cache__write` writes it: halves as they are, TurboQuant rows decoded first into `scratch`
 * (`2 · key_value_heads · head_dimension` halves: the key's, then the value's) by nn's decoder
 * (`nn__matrix__convert_tq_tqfp16`). `from` holds as many as before; its next write takes that row. Answers `to`. Refused:
 * a cache that is not the worker's (OPCT), two of other heads or widths (NKSH), `from` not a full ring or `to` full and no
 * ring (NKFU), a scratch too small (NPBN). */
static sys__heap_node nn_abi__kv_cache__spill(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 3u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    sys__heap_node* from = nn__kv_cache__zzprivate_mine(&argv[0]);
    sys__heap_node* to = nn__kv_cache__zzprivate_mine(&argv[1]);
    if (from == 0 || to == 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    const uint64_t heads = nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__HEADS), head_dimension = nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__HEAD_DIM);
    if (heads != nn__kv_cache__zzpackage_word(to, NN__KV_CACHE__HEADS) || head_dimension != nn__kv_cache__zzpackage_word(to, NN__KV_CACHE__HEAD_DIM))
        return sys__engine__abi__error(NN__KV_CACHE__FAULT_SHAPE);
    const uint64_t capacity = nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__CAPACITY), count = nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__COUNT);
    if (nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__RING) == 0ull || capacity == 0ull || count < capacity)
        return sys__engine__abi__error(NN__KV_CACHE__FAULT_FULL);
    const nn__dispatcher* nn = nn__dispatcher__for(ctx);
    if (nn == 0) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_NO_DEVICE);
    const uint64_t format = nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__FORMAT), halves = heads * head_dimension;
    const uint64_t slot = count % capacity, row = heads * nn__kv_cache__zzpackage_row_bytes(format, head_dimension);
    uint64_t key_at = nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__PLANE_KEYS) + slot * row;
    uint64_t value_at = nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__PLANE_VALUES) + slot * row;
    if (format != NN__DATATYPE_FP16) {
        const uint64_t scratch_at = nn__kv_cache__zzprivate_row(&argv[2], 2ull * halves);
        if (scratch_at == 0ull) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
        const uint64_t bits = nn__kv_cache__zzprivate_bits(format);
        nn->nn__matrix__convert_tq_tqfp16((uint16_t*)(uintptr_t)scratch_at, (const uint8_t*)(uintptr_t)key_at, row,
                                          (const uint8_t*)(uintptr_t)(nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__PLANE_KEY_SCALES) + 2ull * slot * heads),
                                          2ull * heads, bits, heads, head_dimension, ctx->fault_word);
        nn->nn__matrix__convert_tq_tqfp16((uint16_t*)(uintptr_t)(scratch_at + 2ull * halves), (const uint8_t*)(uintptr_t)value_at, row,
                                          (const uint8_t*)(uintptr_t)(nn__kv_cache__zzpackage_word(from, NN__KV_CACHE__PLANE_VALUE_SCALES) + 2ull * slot * heads),
                                          2ull * heads, bits, heads, head_dimension, ctx->fault_word);
        key_at = scratch_at;
        value_at = scratch_at + 2ull * halves;
    }
    const uint64_t fault_reason = nn__kv_cache__zzprivate_write(nn, to, key_at, value_at, 0ull, ctx->fault_word);
    if (fault_reason != 0ull) return sys__engine__abi__error(fault_reason);
    return nn_abi__answer__operand(&argv[1]);
}

/* `(nn__kv_cache__hold cache positions)` — the cache counted as having been written `positions` times since it held none,
 * by a verb that writes its rows itself (a prompt's rows) or by none (0, a conversation from nothing): a ring holds
 * `positions`, its oldest written over past its capacity; a cache that is no ring holds up to its capacity. Answers the
 * positions it did not take, for the next cache of a chain — `positions` less its capacity, or 0 — so a layer's tiers are
 * held by one nested call from the first. */
static sys__heap_node nn_abi__kv_cache__hold(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    sys__heap_node* cache = nn__kv_cache__zzprivate_mine(&argv[0]);
    if (cache == 0 || argv[1].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    (void)ctx;
    const uint64_t positions = argv[1].args[0], capacity = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__CAPACITY);
    const bool ring = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__RING) != 0ull;
    nn__kv_cache__zzprivate_set(cache, NN__KV_CACHE__COUNT, ring || positions < capacity ? positions : capacity);
    return nn__kv_cache__zzprivate_integer(positions > capacity ? positions - capacity : 0ull);
}

/* A head's view of a cache's keys or values. */
static inline sys__heap_node nn__kv_cache__zzprivate_view(const sys__heap_node* argv, unsigned argc, uint64_t plane) {
    if (argc != 2u) return sys__engine__abi__error(SYS__OPCODES__FAULT_ARITY);
    sys__heap_node* cache = nn__kv_cache__zzpackage_of(&argv[0]);
    if (cache == 0 || argv[1].dtype != SYS__KIND__VALUE_INT) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    if (argv[1].args[0] >= nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__HEADS)) return sys__engine__abi__error(NN__PRIMITIVES__FAULT_BOUNDS);
    sys__heap_node* made = sys__heap__make(NN__KIND__KV_CACHE_VIEW);
    if (made == 0) return sys__engine__abi__error(SYS__OPCODES__FAULT_TYPE);
    made[1] = sys__heap_node__nothing();
    made[1].dtype = SYS__KIND__VALUE_INT; made[1].num_args = 0u; made[1].op_code = 0ull;
    (void)sys__heap_object__retain(argv[0].args[0]);                          /* the view's hold on its cache */
    made[1].args[NN__KV_CACHE_VIEW__CACHE] = argv[0].args[0];
    made[1].args[NN__KV_CACHE_VIEW__PLANE] = plane;
    made[1].args[NN__KV_CACHE_VIEW__HEAD] = argv[1].args[0];
    return sys__heap_object__reference_to(sys__heap__offset(made + 1));
}
/* `(nn__kv_cache__keys cache head)` — key-value head `head`'s keys: a matrix of the cache's capacity in rows,
 * `head_dimension` columns, in its format, its rows read up to the cache's length where a list of products runs it (▶
 * `nn__products__of`). Refused: no cache (OPCT), a head past its heads (NPBN). */
static sys__heap_node nn_abi__kv_cache__keys(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    return nn__kv_cache__zzprivate_view(argv, argc, NN__KV_CACHE_VIEW__PLANE_KEYS);
}
/* `(nn__kv_cache__values cache head)` — key-value head `head`'s values, as `nn__kv_cache__keys` answers its keys. */
static sys__heap_node nn_abi__kv_cache__values(const sys__heap_node* argv, unsigned argc, sys__engine__ctx* ctx) {
    (void)ctx;
    return nn__kv_cache__zzprivate_view(argv, argc, NN__KV_CACHE_VIEW__PLANE_VALUES);
}

/* ⭐ A HEAD'S VIEW AS A PRODUCT'S OPERAND (▶ `nn__products__of`): the matrix of its rows — position `t`'s row at
 *   `t · key_value_heads + head` of the plane, so a stride of `key_value_heads` rows and, for TurboQuant, a scale every
 *   `key_value_heads` halves — `capacity` rows, and the worker's word its rows are read up to (`*live_at`). 0, or the
 *   refusal (OPCT) where `operand` is no view. */
static inline uint64_t nn__kv_cache__zzpackage_operand(const sys__heap_node* operand, nn__operand* o, uint64_t* live_at, uint64_t* cache_offset) {
    const sys__heap_node* view = nn__kv_cache__zzpackage_view_of(operand);
    if (view == 0) return SYS__OPCODES__FAULT_TYPE;
    const sys__heap_node* cache = sys__heap__object_full_address(view->args[NN__KV_CACHE_VIEW__CACHE]);
    if (cache == 0 || !sys__heap_object__is_type(cache, NN__KIND__KV_CACHE)) return SYS__OPCODES__FAULT_TYPE;
    const bool values = view->args[NN__KV_CACHE_VIEW__PLANE] == NN__KV_CACHE_VIEW__PLANE_VALUES;
    const uint64_t head = view->args[NN__KV_CACHE_VIEW__HEAD];
    const uint64_t format = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__FORMAT), heads = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__HEADS);
    const uint64_t head_dimension = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__HEAD_DIM);
    const uint64_t row_bytes = nn__kv_cache__zzpackage_row_bytes(format, head_dimension);
    const uint64_t plane = nn__kv_cache__zzpackage_word(cache, values ? NN__KV_CACHE__PLANE_VALUES : NN__KV_CACHE__PLANE_KEYS);
    const uint64_t scales = nn__kv_cache__zzpackage_word(cache, values ? NN__KV_CACHE__PLANE_VALUE_SCALES : NN__KV_CACHE__PLANE_KEY_SCALES);
    const nn__operand none = {};
    *o = none;
    o->at = plane + head * row_bytes;
    o->scales = format == NN__DATATYPE_FP16 ? 0ull : scales + 2ull * head;
    o->scales_stride = format == NN__DATATYPE_FP16 ? 0ull : 2ull * heads;
    o->format = format;
    o->stride = heads * row_bytes;
    o->height = o->rows = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__CAPACITY);
    o->row_start = 0ull; o->column_start = 0ull; o->columns = head_dimension;
    *live_at = nn__kv_cache__zzpackage_word(cache, NN__KV_CACHE__LENGTH_AT);
    *cache_offset = view->args[NN__KV_CACHE_VIEW__CACHE];
    return 0ull;
}

SYS__ENGINE__ABI__ENTRY(nn_abi__kv_cache__create)
SYS__ENGINE__ABI__ENTRY(nn_abi__kv_cache__length)
SYS__ENGINE__ABI__ENTRY(nn_abi__kv_cache__full)
SYS__ENGINE__ABI__ENTRY(nn_abi__kv_cache__write)
SYS__ENGINE__ABI__ENTRY(nn_abi__kv_cache__spill)
SYS__ENGINE__ABI__ENTRY(nn_abi__kv_cache__hold)
SYS__ENGINE__ABI__ENTRY(nn_abi__kv_cache__keys)
SYS__ENGINE__ABI__ENTRY(nn_abi__kv_cache__values)

#endif /* SILVANN__PACKAGES_NN_CPU_OPCODES_KV_CACHE__ABI_CUH */
