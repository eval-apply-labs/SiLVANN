# Platforms — what SiLVANN is tested on, and what it is not yet

The README's short table, in full. A platform not listed here may well work; one that does not is an issue to open.

## Tested

**Linux with AMD Instinct MI50 (gfx906), ROCm 6** — `amd_rocm6_wave64`
- a model on one card, and the 27B's layers over two and four (tensor parallelism)
- DeepSeek-V4.1-Flash on one card with its experts on the CPU, checked against DeepSeek's own code; over both MI50s;
  and on the CPU alone from the disk

**Linux with an NVIDIA GeForce RTX 5060 Ti (sm_120), CUDA 12.9, driver 595**
- every pack but GLM's checked against Hugging Face, the 35B's tier of experts included

**Linux with AMD Instinct MI50 (gfx906), ROCm 7.2.4, in the container** — `amd_rocm10`
- Qwen 3.5 2B and 4B `D4`, Ministral 3 14B `D4` and Qwen 3.6 35B-A3B `D8E4` (its experts on the CPU) checked against
  Hugging Face on one card, the 4B over two (tensor parallelism); the same tokens as ROCm 6's family on the same card,
  a 2,000-word prompt read as fast or 3 to 4 % faster and the answer 2 to 5 % slower: the 2B 167 tokens a second against
  176, read at 1,918 positions a second against 1,850
- and on Debian 13, its own kernel's amdgpu (6.12), two 32 GB MI50s (v1.8.0's candidate): Qwen 3.6 35B-A3B `D8E4`
  checked against Hugging Face on each card, 97 tokens a second; Inkling 2 Mini with its cache in tiers checked against
  Hugging Face and against its cache in halves, 40.6 tokens a second after 2,000 positions and 33.1 after 20,000; the
  server, given both cards, which have no peer access there, running it on one with its whole 1,048,576 positions

**Linux with an AMD Instinct MI355X (gfx950), TheRock's ROCm 7.14** — `amd_rocm10` (rented)
- nn's verbs and the family's doors on the card; Qwen 3.6 35B-A3B checked against Hugging Face; GLM 5.3 Flash whole on the
  card, 66-69 tokens a second, its prompt 304-307 positions a second with the matrix cores against 127 without
- 1.13.0: the window's scores on the matrix cores too, the door bench and nn's verbs on the card; Inkling 2 Mini's
  20,000-token prompt read at 583-584 positions a second with the matrix cores against 364-365 without, 69 tokens a second
  after it; Qwen 3.6 35B-A3B's 16,000-token prompt 814-815 against 532, 122-126 tokens a second after it

**Linux with an AMD Instinct MI350X (gfx950), TheRock's ROCm 7.14** — `amd_rocm10` (rented)
- 4.0.0: nn's verbs and the family's doors on the card, each against nn's reference; Qwen 3.5 4B and Qwen 3.6 35B-A3B (whole on
  the card) checked against Hugging Face in each arithmetic; the int8 and fast float products on its matrix cores — the 4B's
  prompt in int8 at 4,904 positions a second, the 35B decoding at 156 tokens a second

**Linux with an AMD Instinct MI300X (gfx942), ROCm 10.2** — `amd_rocm10` (rented)
- 4.0.0: the family's doors on the card, each against nn's reference; Qwen 3.5 4B checked against Hugging Face in each
  arithmetic, decoding at 191 tokens a second; Qwen 3.6 35B-A3B whole on the card at 159

**Linux with an NVIDIA H100 (sm_90) and a B200 (sm_100), CUDA 12.8, driver 595** (rented)
- the family's doors and nn's verbs on each card; the 35B, the 122B and the 27B checked against Hugging Face on the H100
  (the 35B 117-121 tokens a second after a 2,000-word prompt, the 122B 69-70, every expert on the card)
- GLM 5.3 Flash whole on the B200, every expert on the card: 40 tokens a second after a 2,000-word prompt, read at 354-374
  positions a second, its answer the one GLM gives with its experts on the CPU
- Qwen 3.8 27B `D4` on the B200 at 69.7-69.9 tokens a second after a 2,000-word prompt, checked against Hugging Face

**Linux with an NVIDIA A100 (sm_80), CUDA 13.4, and an A40 (sm_86)** (rented)
- nn's verbs and the family's doors on the A100; Qwen 3.5 4B and Qwen 3.8 27B `D4` checked against Hugging Face; the 27B
  43.8-44.0 tokens a second after a 2,000-word prompt on the A100, 28.7 on the A40

**Linux with two NVIDIA A40s, each on its own processor socket** (rented)
- tensor parallelism: Qwen 3.5 4B and Qwen 3.8 27B `D4` over both cards checked against Hugging Face, the 27B the same
  logits to the bit boot to boot, 38.3-38.5 tokens a second after a 2,000-word prompt against 28.8 on one card
- GLM 5.3 Flash on one A40, its experts in RAM on the CPU, checked against Hugging Face's video; 12.4-12.7 tokens a second
  after a 2,000-word prompt with a 34 GB tier of experts on the card — `sockets` 1 there, the container refusing the
  memory policy a worker on each socket asks for

**Linux with an NVIDIA GeForce GTX 1660 (sm_75, Turing)** (rented)
- nn's verbs and the family's doors; Qwen 3.5 4B `D4` checked against Hugging Face, 12.2-12.4 tokens a second

**Linux with an NVIDIA Tesla V100 (sm_70, Volta), CUDA 12.9** (rented)
- nn's verbs and the family's doors; Qwen 3.6 35B-A3B `D8E4` checked against Hugging Face, its experts on the CPU; Qwen
  3.5 4B `D8` read a 2,000-word prompt at 864-875 positions a second and answered at 64 tokens a second (through OpenCL
  1.2 on the same card: 229 and 50)

**Linux inside WSL2 with an RTX 3060 (sm_86) and an RTX 4050 (sm_89), laptops' GPUs** (rented)
- nn's verbs and the family's doors on each; Qwen 3.5 4B `D4` checked against Hugging Face

**The CPU alone**
- AVX2 on a Xeon E5-2680 v4, AVX-512 on a Xeon W-2123
- `x86_base`, for a processor without AVX2 (SSE4.2 and POPCNT): nn's verbs, and Qwen 3.6 35B-A3B with its experts on it
  beside an MI50 checked against Hugging Face, at 2.3 tokens a second — on the Xeon E5-2680 v4 told it has no AVX2; and
  on a Xeon E5-2695 v2 with DDR3 memory (Ivy Bridge: AVX and F16C, no AVX2), chosen by the boot itself — Qwen 3.5 4B on
  the CPU alone checked against Hugging Face, Inkling 2 Mini on the CPU and beside an RTX 5060 (rented, v2.0.0)
- Arm: the DGX Spark's Grace (GB10, aarch64) — Qwen 3.5 4B and Qwen 3.6 35B-A3B checked against Hugging Face, and the 35B
  whole in the GB10's shared memory through its GPU (sm_121) at 59 tokens a second (rented); NVIDIA's family built for
  it with CUDA 13.0 — 13.3's `ptxas` runs out of memory on the family's source for sm_121, 13.0's stays near 1 GB

**Android, a phone's Arm cores, in Termux — experimental** ([`android.md`](android.md))
- a Razer Edge (Snapdragon G3x Gen 1): Qwen 3.5 2B `D4` checked against Hugging Face, 7.0-7.7 tokens a second with
  `SILVANN_ARM_INT8=1`; the server and the CLI there

**Linux inside WSL2 with an AMD Radeon RX 9070 XT (gfx1201), ROCm 7.2** — `amd_rocm10`, in wave64 (rented)
- nn's verbs and the family's doors on the card, the card found inside WSL2 with nothing set; Qwen 3.5 4B `D4` checked
  against Hugging Face, 118-120 tokens a second after a 2,000-word prompt, read at 1,859-1,876 positions a second
  (through OpenCL 2.0 on the same card: 72 and 525)
- 1.13.0: the prompt's 4-bit expert products and the window's scores on its matrix cores (WMMA), the door bench and nn's
  verbs on the card — a 256-row chunk through a 4-bit expert's matrix 2.1-2.2× faster than on its dot products, the
  window's scores 1.3×

**Linux inside WSL2 with an AMD Radeon RX 9060 XT (gfx1200), ROCm 7.2** — `amd_rocm10`, in wave64 (rented)
- nn's verbs and the family's doors on the card, found with nothing set; Qwen 3.5 4B `D4` checked against Hugging Face,
  77-79 tokens a second after a 2,000-word prompt, read at 1,208-1,210 positions a second (through OpenCL 2.0 on the
  same card: 52 and 340)

**Linux inside WSL2 with an AMD Radeon RX 7800 XT (gfx1101), ROCm 7.2** — `amd_rocm10`, in wave64 (rented)
- nn's verbs and the family's doors on the card; Qwen 3.5 4B `D4` checked against Hugging Face, 110-112 tokens a second
  after a 2,000-word prompt, read at 1,464-1,468 positions a second (through OpenCL 2.0 on the same card: 57 and 389-390)

**Linux inside WSL2 with an AMD Radeon RX 7900 XTX (gfx1100), ROCm 7.2** — OpenCL 2.0 (rented, before 1.13 took RDNA3 to
`amd_rocm10`)
- Qwen 3.5 4B `D4` and Qwen 3.6 35B `D8E4` whole on the card checked against Hugging Face: the 35B 20 tokens a second after
  a 2,000-word prompt, read at 270 positions a second

**OpenCL 2.0 with sub-groups, on the MI50**
- the 27B and the 35B checked against Hugging Face; the 27B answering at 9-11 tokens a second and reading a prompt at 49
  positions a second
- the 122B's tier of experts: 11.7 tokens a second with 18 GB of the card (9.7 without)

**OpenCL 1.2 through NVIDIA's OpenCL, on the RTX 5060 Ti**
- the 27B checked against Hugging Face, at 1.6 tokens a second (the family is for integrated GPUs)

**OpenCL 1.2 through NVIDIA's OpenCL: a GTX 1080 Ti (Pascal) and a Tesla V100 (Volta)** — the cards CUDA's family did not
take before 1.11 (rented)
- nn's verbs and the family's doors on each; Qwen 3.6 35B-A3B checked against Hugging Face on both — on the V100 whole on
  its 32 GB at 46 tokens a second, Qwen 3.5 4B at 62

**OpenCL 1.2 through Intel's OpenCL: a Rocket Lake's UHD P750 (Gen12, 32 units), Intel's compute runtime 26.40** —
`intel_opencl1_igpu` (rented)
- nn's verbs; Inkling 2 Mini `D8E4` checked against its oracle, with its experts on the CPU and on the GPU — at 4.4 and
  3.4 tokens a second, where the PC's 8-core Xeon E-2388G alone runs it at 6.5; on Linux the GPU is used when asked for
  (`SILVANN_IGPU_CPU=1`)

**OpenCL 1.2 through Intel's OpenCL: an Arc Pro B70 (32 GB), OpenCL 3.0 NEO** — `intel_opencl1_igpu` (rented)
- nn's verbs and the family's doors, each against nn's reference (879 of 879), and sys's memory regions; Qwen 3.5 4B, Ministral
  3 14B and Qwen 4 35B-A3B checked against Hugging Face — the Qwen 3.6 35B-A3B whole on its 32 GB at 62 tokens a second, the 4B
  at 62
- a prompt's integer GEMMs on its XMX matrix engines with nn's bytes: the experts' GEMM 2.8 times as fast
- Ministral 3 through the program's boot, its logits the Python boot's bit for bit (Qwen's program does not stand up OpenCL 1.2
  yet)

**Windows with an NVIDIA card, natively** (an RTX 5070 Ti, a Ryzen 7 5800X)
- built from source with CUDA 13.4, Ministral 3 14B `D4` on the card ([`users.md`](users.md#on-windows))
- a GTX 1080 Ti through OpenCL 1.2 (the portable app, two Xeon E5-2620 v4; rented): Qwen 3.6 35B-A3B `D8E4`, its
  experts in RAM and a 3 GB tier of them on the card, at 11 tokens a second after a 2,000-word prompt

## Not yet tested

**On Windows**
- the prebuilt libraries on a PC (GitHub's runners, which build them, have no card)
- the CPU alone, a model's experts on the CPU or read from the disk
- AMD's and Intel's GPUs through OpenCL
- a Radeon RX 9060 or 9070 through AMD's HIP (`amd_rocm10`, in the libraries from 1.6.0): built by a runner with no
  card, from the source that runs these cards on Linux and inside WSL2 (above); it needs AMD's HIP runtime for Windows,
  `amdhip64_7.dll`, and the card goes through OpenCL 2.0 where the PC has none

**On Linux**
- booted from a USB SSD

**NVIDIA**
- DeepSeek-V4.1-Flash on an NVIDIA card
- the B300 (sm_103), which the CUDA family is built for — every other generation it is built for, sm_70 to sm_121, has
  run (above); Kepler and Maxwell, which go to OpenCL 1.2 as Pascal does
- a Volta card on Windows: the libraries are built for it from 1.11.0 by the CUDA that runs it on Linux (12.9)

**AMD**
- the MI100 and the MI200s — gfx908, gfx90a — which `amd_rocm10` is built for with ROCm 7 or later, its prompt's GEMM tiles
  on their matrix cores; it has run on an MI300X, an MI350X, an MI355X and, in the container, on the MI50 (above)
- the AMD container image on a card other than the MI50 — an MI100 or later, a Radeon RX 9060 or 9070 — and an MI50
  beside one of them in one container ([`docker/README.md`](../docker/README.md#the-images)); an MI60 or Radeon VII on
  ROCm 7
- a Radeon on Linux outside WSL2; RDNA4's matrix instructions (WMMA) on the RX 9060 (gfx1200), which have run on the RX
  9070 XT's gfx1201 alone; RDNA3 through `amd_rocm10` on the RX 7900s (gfx1100) and RX 7600s (gfx1102), which it is built
  for and which have not run it — the RX 7800 XT's gfx1101 has; on Windows RDNA3 stays on OpenCL 2.0. Any Radeon before
  RDNA3 goes to OpenCL 2.0

**OpenCL on other devices**
- Intel's GPUs other than the two above: `intel_opencl2` takes those whose OpenCL shares memory with the CPU finely
  (fine-grained SVM — Gen9 to Gen11, by Intel's published versions), and every other Intel GPU goes on to
  `intel_opencl1_igpu`: those before Gen9, and from Gen12 on, whose OpenCL shares it coarsely alone, the Arcs among them. On an
  integrated GPU the model's memory is read where it is, not copied to the GPU
- an integrated GPU computing a model's experts read from the disk, with a card's tier filled from their cache in RAM
  (v1.8.0): run with the processor's own OpenCL (PoCL) standing in for the integrated GPU, beside an MI50 — Qwen 3.6
  35B-A3B checked against Hugging Face — and on no integrated GPU yet
- which card goes to OpenCL 1.2 and which to 2 is a best guess from the vendors' published versions — OpenCL 1.2: every
  NVIDIA card CUDA does not take, Intel's GPUs the 2.0 families see none of, AMD's TeraScale and GCN 1; OpenCL 2: the
  rest. A card on the wrong one is an issue to open, with its `clinfo`

**The CPU**
- AVX-512 on processors other than Skylake (AMD's Zen 4 and 5, later Xeons)
- `x86_base` on processors without AVX2 other than the Xeon E5 v2 (Nehalem, Westmere, Sandy Bridge, the Pentiums and
  Celerons, AMD's before Excavator)

## Not supported

- macOS
