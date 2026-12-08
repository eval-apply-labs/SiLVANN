# Adding a silicon family

A **silicon family** is a runtime plus the traits a build is compiled for — ROCm 6 on 64-wide AMD
cards, CUDA 12 on NVIDIA cards from Turing on. A card is named by its instruction set (`gfx906`,
`sm_86`), and it goes to the highest-numbered family that includes it and works on this machine.

The packages **ask** — each lists in its `contracts/abi/gpu.cuh` what it needs from silicon — and a
family **answers**. A family's folder holds only what differs between silicon: the vendor's calls
for memory, copies and waiting, the one call that starts a kernel, and the arithmetic whose results
differ by vendor. The kernels, the doors that launch them and everything else belong to the packages,
and a family compiles them against its answers.

## What a family is made of

```
silicon_families/<family>/
  includes.cuh   which cards it takes — a TARGETS row, and <family>__includes(card)
  sys.cuh        sys's doors: memory, copies, waiting, the side channel, and the devices
  nn.cuh         nn's primitives where the family's silicon does them its own way — launch, always, on a card —
                 each nn_<family>__silicon__<p>; nn's base answers the rest
  <package>.cuh  one per package the family supports: that package's requests
                 (packages/<package>/contracts/abi/gpu.cuh), answered
  manifest.cuh   includes each <package>.cuh above, and nothing else — no one outside the family names them
  unit.cuh       its whole translation unit, which the build compiles into libsilvann_<family>.so
```

⚖ *"a folder for primitives and one for overrides so it is clear what is expected to run and what are
performance upgrades"*. A family may split itself in two, as `x86_avx2/` does:

```
  primitives/    the answers above — sys.cuh, nn.cuh, and whatever they share. Required: the family does
                 not build without every one (the conformance rule reads primitives/ as the family's own)
  overrides/     a door's faster body, put into the package's table in place of the generic one by the
                 hook `SYS__SILICON_FAMILY__OVERRIDE_DOORS(tables)` (entry.cuh). Optional: an override
                 falls back to the package's generic door for anything it does not cover, so removing
                 the folder loses nothing but speed
```
An override of nn's door `nn__<object>__<method>` is `nn_<family>__<object>__<method>`, beside nn's own
`nn_base__<object>__<method>` — `nn_amd_rocm_base__vector__rotate_halves` and `nn_base__vector__rotate_halves` both
answer `nn__vector__rotate_halves` — the family the source both AMD families are built from where two share it.
An override computes what the generic body computes, and a package publishes what an override may reuse
of its definitions as its base's (nn's: `nn_base__turboquant__levels`, `nn_base__turboquant__levels_int8`,
`nn_base__turboquant__quantise`, `nn_base__half__from_float`, and each door's kernel body
`nn_base__<object>__<method>_body`), so an override never restates a definition or reaches into a private name.
`amd_rocm_base/` has an `overrides/` (the TurboQuant gemvs at 4 bits through `v_dot4_i32_i8` and
`v_dot2_f32_f16`, the exact one at 8 bits too, the rotation as a butterfly through wave shuffles, and the prompt's
GEMM tiles on the matrix cores where the card has them) while its primitives sit at its root.

⭐ TWO FAMILIES FROM ONE SOURCE — `amd_rocm6_wave64` (the MI50, ROCm 6) and `amd_rocm10` (the MI100 on, ROCm 7 and
later) are each a card list (`includes.cuh`) and a `unit.cuh` that builds `amd_rocm_base`: it defines
`SYS__SILICON_FAMILY__THIS amd_rocm_base` (the names its doors carry) and `SYS__SILICON_FAMILY__IS` the family (its
number and name), `AMD_ROCM_BASE__TAKES(card)` its own `includes` and `AMD_ROCM_BASE__NAME` its name. The base is no
roster row; the seam rule holds a family built from it to what the base defines (`silicon_seam_conformance._source`).

Where nn gives a door a one-row and a many-row form that agree to the bit (`test/src_abi_verbs_on_device.cpp`, in the
development repository, names them), a family that overrides one form with its own arithmetic overrides the other with
the same. nn's many-row residual doors (`nn__matrix__attention_weights`, `nn__matrix__attention_residual_mix` and their TurboQuant
pair) keep it for every family by their definition — the family's own one-row door, a row at a time, through its own
table (`sys__silicon__own_dispatcher`) — so a family need only override them to run a chunk's rows in one launch.

⛳ A FAMILY WHOSE BLOCKS ARE THREADS OF THIS PROCESS — the CPU — defines
`SYS__SILICON_FAMILY__RUNS_ON_HOST_THREADS` in its `unit.cuh`. nn then compiles no kernel: each door packs
its arguments into a struct and hands the launch a block function, which the family's pool runs once for
every block. ▶ `x86_avx2/primitives/pool.cuh` for a pool sized to the machine's free cores.

`sys.cuh` and `nn.cuh` are two instances of the same rule: **a family supports a package by answering
what that package asks.** A new package that runs on a card lists its requests in its own
`contracts/abi/gpu.cuh`, and each family that supports it gains a `<package>.cuh` answering them.

## Steps

### 1. Name it and give it its number

The name is `<vendor>_<runtime><major>_<trait>` — `amd_rocm7_wave64`, `nvidia_cuda13`. It is the
folder's name, the prefix of every function the family defines, the name of its binary and the name
a boot asks for it by.

Its number places it in the roster, `SILICON_FAMILIES__LIST` in `roster.cuh`: the host is 0, `x86_avx2` 50,
`arm_neon` 55, `arm_gb10` 60, `nvidia_opencl1` 75, `intel_opencl1_igpu` 80, `khronos_opencl2` 100, `intel_opencl2`
150, `amd_rocm6_wave64` 200, `amd_rocm10` 250, `nvidia_cuda12` 300. Numbers leave gaps on purpose, so a family can
be placed between two others; they must rise down the list, and the build refuses one that does not, or one past
`SYS__SILICON_FAMILY__SLOTS`. Numbers never move and are never reused, because a machine records the
number of the silicon it stood up on.

⛔ **The number is also the preference,** which is why the roster is tended by hand and not enrolled
like a package is. A card that several families include is offered to the highest number first. So a
new family must never be a worse choice than an older one that takes the same cards. If it would be,
list fewer cards in it; renumbering is not an option.

### 2. `includes.cuh` — the cards it takes

```c
#define AMD_ROCM7_WAVE64__TARGETS(X)  X(gfx942) X(gfx950)

static inline bool amd_rocm7_wave64__includes(const char* card) { … }
```

Copy `amd_rocm10/includes.cuh` and change the row. The row is the one list of what the family
is: the build script reads its targets from it, so a family cannot take a card its binary has no
code for. List only cards the vendor's support matrix says the runtime supports — AMD's ROCm
compatibility matrix, NVIDIA's CUDA release notes. A card not named here is not taken, even a newer
one of the same line. The OpenCL families, whose kernels the driver compiles, also take the cards `opencl_versions.cuh` assigns them.

### 3. `sys.cuh` — sys's doors

Every door in `packages/sys/contracts/abi/gpu.cuh`, each a plain host function named
`sys_<family>__<object>__<method>`, taking the door's parameters. `amd_rocm_base/sys.cuh` is the model: each is one
or two calls into the vendor's runtime.

Three of them are the devices, and they count **only the cards this family includes**, in the
vendor's order. The vendor numbers every card its driver shows; a family numbers its own:

```
sys_<family>__device__count()    how many cards the runtime shows that <family>__includes() takes
sys_<family>__device__bind(i)    make the i-th of those the calling thread's
sys_<family>__device__bound()    which of those the calling thread is on, or 0xFFFFFFFF
```

A machine with no card of the family — or no driver — answers zero rather than failing.

### 4. `nn.cuh` — nn's primitives

nn's bodies call each primitive by its door, `nn__silicon__<p>`, and nn answers every one itself
(`packages/nn/gpu/silicon.cuh`): a body as one lane of one block, libm's arithmetic, the software half. A family
answers one where its silicon does it its own way, as `nn_<family>__silicon__<p>`, and names it right after:

```c
static __device__ inline uint32_t nn_<family>__silicon__lane(void) { return (uint32_t)threadIdx.x; }
#define NN__SILICON__LANE__ANSWER nn_<family>__silicon__lane
```

The primitives, with the signatures nn's base gives them (`packages/nn/contracts/abi/gpu.cuh`):

```c
static inline void nn_base__silicon__launch(const void* kernel, const char* name, uint32_t blocks,
                                            uint32_t threads, void** args, const size_t* sizes,
                                            uint32_t count);    /* start one kernel; nn's only for host threads */
static __device__ inline float nn_base__silicon__expf(float x);
static __device__ inline float nn_base__silicon__sqrtf(float x);
static __device__ inline float nn_base__silicon__logf(float x);
static __device__ inline float nn_base__silicon__cosf(float x);   /* RoPE's angles */
static __device__ inline float nn_base__silicon__sinf(float x);
static __device__ inline uint32_t nn_base__silicon__lane(void);   /* which lane of its block a body runs on */
static __device__ inline uint32_t nn_base__silicon__lanes(void);  /* how many lanes the block has */
static __device__ inline uint32_t nn_base__silicon__block(void);  /* which block, of how many */
static __device__ inline uint32_t nn_base__silicon__blocks(void);
static __device__ inline float nn_base__silicon__lanes_sum(float part);  /* every lane's part, added; waits for all */
static __device__ inline float nn_base__silicon__lanes_max(float part);
static __device__ inline void nn_base__silicon__lanes_sums(float* parts, uint32_t n);  /* n sums at once, each as lanes_sum */
static __device__ inline float nn_base__silicon__half_to_float(uint16_t h);  /* exact everywhere; a card's own instruction is cheaper */
static __device__ inline float nn_base__silicon__dot2(uint32_t a, uint32_t b, float c);  /* c + a.lo·b.lo + a.hi·b.hi */
static __device__ inline nn__gemm_tile nn_base__silicon__gemm_tile(void);  /* the tile it likes its GEMM in */
```

A card answers the lane and block four, the three folds, its fast arithmetic and its half instruction; a CPU family its
pool's blocks and its own half conversion. Inside the family's file, which is compiled before the doors exist, it calls
its own answers by name, and nn's base where it has none.

`nn__silicon__launch` starts a kernel on `blocks` of `threads`, with `args` pointing at each of its
`count` arguments and `sizes` giving each one's width. A runtime that launches by pointer —
`hipLaunchKernel`, `cudaLaunchKernel` — takes `kernel` and ignores the rest. One that finds kernels by
name in a program it compiled takes `name`, `sizes` and `count`: the OpenCL 2.0 families (`khronos_opencl2_base`) are
that case, and define `SYS__SILICON_FAMILY__KERNELS_BY_NAME` so nn compiles no kernel for them, and their kernels come
from `scripts/opencl_kernel_source.py` instead. The OpenCL 1.2 families (`khronos_opencl1_base`) are the same, from
`scripts/opencl1_kernel_source.py`, which works out every pointer's address space from the kernels down,
so nn's bodies name none; it also adds after a kernel's own arguments the buffers its addresses are in. nn's doors (`packages/nn/gpu/doors.cuh`) are written
once against it, for every family.
The arithmetic is the precise function, never a fast approximation: `packages/nn/contracts/abi/gpu.cuh`
says why for each. The lanes are the runtime's own thread index and block width (`threadIdx.x`,
`blockDim.x`; `get_local_id(0)`, `get_local_size(0)`), and a family that runs no kernel answers 0 and 1.
A door starts at most `NN__SILICON__LANES_MAX` lanes in a block — 256, the MI50's OpenCL limit — so a
family must run a block of 256.

### 5. `unit.cuh` — the translation unit

```c
#include <the vendor's runtime header>
#include "manifest.cuh"
#include "../../packages/manifest__gpu.cuh"
#define SYS__SILICON_FAMILY__THIS <family>
#include "../entry.cuh"
```

Nothing else. The family's own `manifest.cuh` names its answers, one `<package>.cuh` each, so supporting a
new package is a file and a line there. Which headers each package's card side needs is that package's
business (`packages/<pkg>/manifest__gpu.cuh`), so a family names no package header.

### 6. The roster

In `roster.cuh`, include the family's `includes.cuh` beside the others and add its row where its number falls —
here between `amd_rocm10`'s and `nvidia_cuda12`'s:

```c
X(275u, AMD_ROCM11_WAVE64, amd_rocm11_wave64, amd)
```

The last column is the vendor. **Two families of one vendor are never opened in one process.** A
second ROCm's HIP would be bound to the first one's HSA runtime, which the loader matches by name.
Cards that need two families of one vendor need a process each.

### 7. The build

In `scripts/build_silicon_families.sh`, add a case for the family: its compiler, reading its targets
from its TARGETS row, and building `unit.cuh` into `build/silicon_families/libsilvann_<family>.so`
with hidden visibility. Copy the nearest existing case. The script builds every family on the roster
but the host, so a family with no case is reported as having no recipe.
The build checks that the binary exports `silvann_silicon_family_get` and nothing else of ours.

### 8. A new vendor only: naming its cards

`cards_present.cuh` finds the cards on the machine **before any family is loaded**, from the kernel
driver or the vendor's driver library — never from a vendor runtime. A new vendor needs a way to
name its cards there, in the same form its TARGETS row uses.

## Proving it

`src_claim_gate.py` and `build_silicon_families.sh` ship in a release's `engine/scripts/`; the other checks are in the
development repository:

```
python3 scripts/src_claim_gate.py            silicon_seam_conformance checks every door and request
                                             the family defines, by signature and scope
python3 scripts/src_c_subset_gate.py         names stay in their tiers
bash scripts/src_silicon_family_choice.sh    the order and the rules of the choice
bash scripts/build_silicon_families.sh       it builds, and exports one symbol
```

And on a machine with one of its cards:

```
bash scripts/src_silicon_family_check.sh     it loads, counts its devices, and a worker runs on each
bash scripts/src_abi_verbs_on_device.sh      every nn verb on the card against the host
python3 test/src_wheel_silicon_families.py   the wheel gives the card to it
```

`e.cards()` shows every card, the family that took it, and every family it was offered to, with the
reason a family was passed over.

## A family that does not answer everything

A family can be incomplete while it is being written, or when a package adds a request that no one
has answered for it yet. Before compiling a family, the build asks which requests it does not answer
(`scripts/silicon_family_unanswered.py <family>`, using the same reading as the claim gate). If there
are any:

- the family is **skipped**, not compiled, and the build carries on with the others and exits cleanly:
  `⚠ amd_rocm7_wave64 skipped — not built: it does not answer nn_amd_rocm_base__silicon__launch`;
- the reason is left beside where the binary would be, as `libsilvann_<family>.skipped`, and the wheel
  reads it. `e.cards()` shows it against the card, and the card goes to the next family down that
  includes it, or to none;
- the claim gate notes the skip and stays green, but still fails on anything the family defines with
  the wrong signature.

The host family is compiled into the program itself, so a request it does not answer is a program that
does not build, and the gate fails on it.

## What does not go in a family

- **A kernel, or a door.** Those are the package's, in `packages/<pkg>/gpu/`, written once against
  `nn__silicon__launch`.
- **Anything a package did not ask for.** If a package needs something new from silicon, the package
  declares it in its `contracts/abi/gpu.cuh`. The conformance rule then requires it of every family,
  and each family answers it.
- **A package's headers.** `unit.cuh` includes `packages/manifest__gpu.cuh` and nothing else of the
  packages.
