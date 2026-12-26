#ifndef SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_INT8_SHAPE_CUH
#define SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_INT8_SHAPE_CUH
/* fastGEMMint8's tile (▶ kernels.cuh's `fast_int8`), read by the kernel, by the door that sizes its launch and by the generator,
 *   which writes the tile's helper (`xmx_i8_regs`) for it: a work-group `INT8_SGM` × `INT8_SGN` sub-groups, each `INT8_MT · 8`
 *   pairs by `INT8_NT · 16` weight rows in int32 registers — 4 × 2 tiles, 64 a lane, what the family's 128-register program holds
 *   without spilling (`MEASURED` on the B70, the prototype `micro_i8.py`: 4 × 4 tiles 285 µs at 9216 × 2560 × 1,024 in 256
 *   registers, 4 × 2 442 in 128; measurements/2026-12-21_six_int8_xmx_b70.md). */
#define KHRONOS_OPENCL1_BASE__INT8_SGM 4u
#define KHRONOS_OPENCL1_BASE__INT8_SGN 4u
#define KHRONOS_OPENCL1_BASE__INT8_MT 4u
#define KHRONOS_OPENCL1_BASE__INT8_NT 2u
#endif /* SILVANN__SILICON_FAMILIES_KHRONOS_OPENCL1_BASE_OVERRIDES_INT8_SHAPE_CUH */
