# SiLVANN

> **Public beta, v2.0.1.** The normal path has been tested on a reasonable sample of cards, but a bug-free experience is
> not expected yet. It is shared for enthusiasts with patience, who can follow a guide and do some troubleshooting. The
> cards it has run on — NVIDIA's from a GTX 1080 Ti to a B200, AMD's MI50, MI355X and RDNA4 Radeons, and Windows natively
> on one PC — are in [`docs/platforms.md`](docs/platforms.md); less common setups may not behave as expected, and a
> report from one is welcome (Issues → **Hardware report**). macOS is not supported.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/silvann_dark.svg">
  <img src="docs/images/silvann_light.svg" alt="SiLVANN: a model is a Lisp program it carries, written against its
  model package and nn, the Neural Network library, over the Eval-Apply Generalized Interpreter (sys, the language's
  verbs, and engine, the evaluator on the CPU) on Linux or Windows; each verb launches its arithmetic on the worker that
  holds the data, a GPU or a CPU through a silicon family, and only tokens come back.">
</picture>

**Silicon Linked Virtualized Architecture for Neural Networks** — a from-scratch inference engine for large language
models, and the three things it is made of:

- **a virtualized architecture, as the JVM is one** — the Eval-Apply Generalized Interpreter: a machine of its own, run
  over the host's. Its programs are written in a small Lisp and evaluated on the CPU, which hands their arithmetic to
  whichever silicon holds the data. It keeps its own heap of reference-counted objects and a run queue on every worker —
  a CPU socket, a graphics card — and a program hands work to a worker with the answer that work will fill. Its
  multitasking is **preemptive, but not protected**: a computation gives its worker up, at the end of a verb, once it
  has run 50 ms and something else waits there (the slice every machine boots with; booted with none, a step runs until
  it ends or queues the step that continues it); a computation waiting on an answer not there yet is parked, and its
  worker runs other work until it fills; an idle worker sleeps until work is queued for it; a process can be killed, its
  queued work answered with an error. Not protected: a verb runs to its end, and every program shares one heap. Of the
  host it asks only primitive calls — threads, locks and conditions, a clock, memory, files, and opening a library: a
  silicon family is such a library, wrapping a driver's functions (HIP, CUDA, OpenCL) or the CPU's vector units —
  answered for Linux and for Windows in one file each;
- **its language's verbs** (`sys`) — what a program says to that machine: names and environments, objects, arrays and
  lists, a dictionary, files, and computations — handed to a worker, waited on, moved to another worker, run without
  being preempted, killed;
- **the Neural Network library** (`nn`) — the arithmetic, the memory structures and the words a model is written in.

A model is a program in that language (`engine/src/packages/ai_qwen_3`, `engine/src/packages/ai_z__glm_5_3`), and the
weights are packed with TurboQuant: rotated rows at 4 or 8 bits, so a 35-billion-parameter model fits in 19 GB.

Nothing in the language or its operating system knows about neural networks: `nn` is a package written on top of them,
and they stand on their own (`engine/src/packages/sys/README.md`). Python hosts the engine today — the runtime that loads
a model, the chat and the server — through the engine's C interface, which a program in any language can call.

## Models, and what they run on

The model for each kind of machine, from no card to two server cards — the card, the RAM, the CPU and the disk it was
measured on, how fast it reads a prompt and answers after one:

<!-- rates:readme -->
| GPU | RAM | CPU | Disk | Model | Setup | Prefill | Decode | Max context |
|---|---|---|---|---|---|---|---|---|
| [a phone](docs/android.md) | 5.4 GB | 8 Arm cores | — | [Qwen 3.5 2B](docs/models.md#qwen-35-2b) `D4` | Android (Termux), experimental | 15.2-15.9 positions/s | 8.02-9.60 tokens/s after 163 | — |
| [none](docs/results.md#no-graphics-card) | 62 GB | 4 cores | — | [MiniCPM5-15B-A2.5B](docs/models.md#minicpm5-15b-a25b) `D8E4` | the CPU alone, the experts in RAM | 4.4 positions/s | 3.01 tokens/s after 20k | — |
| [4 GB](docs/results.md#a-4-gb-card) | 8 GB | 4 cores | SATA SSD | [MiniCPM5-15B-A2.5B](docs/models.md#minicpm5-15b-a25b) `D8E4` | the experts from the disk, no tier, using OpenCL | 16.2 positions/s | 6.72 tokens/s after 20k | 100,352 |
| [8 GB](docs/results.md#an-8-gb-card) | 8 GB | 4 cores | NVMe, 5.7 GB/s | [Qwen 4 35B-A3B](docs/models.md#qwen-4-35b-a3b) `D8E4` | the experts and the n-gram table from the disk, a tier lent the cache, the prompt streamed onto the card | 380.5 positions/s | 17.05 tokens/s after 90k | 94,208 |
| [8 GB](docs/results.md#an-8-gb-card) | 16 GB | 4 cores | — | [Inkling 2 Mini](docs/models.md#inkling-2-mini) `D8E4` | the experts in RAM, a tier lent the cache, the prompt streamed onto the card | 198.4 positions/s | 19.16 tokens/s after 100k | 264,192 |
| [16 GB](docs/results.md#a-16-gb-card) | 16 GB | 4 cores | — | [Inkling 2 Mini](docs/models.md#inkling-2-mini) `D8E4` | the experts in RAM, a tier lent the cache, the prompt streamed onto the card | 339.6 positions/s | 35.46 tokens/s after 100k | 745,472 |
| [16 GB](docs/results.md#a-16-gb-card) | 62 GB | 4 cores | — | [Qwen 4 35B-A3B](docs/models.md#qwen-4-35b-a3b) `D8E4` | the experts and the n-gram table in RAM, a tier lent the cache, the prompt streamed onto the card | 405.4 positions/s | 31.99 tokens/s after 100k | 300,032 |
| [16 GB](docs/results.md#a-16-gb-card) | 12 GB | 4 cores | NVMe, 5.7 GB/s | [Qwen 3.8 Flash-Next](docs/models.md#qwen-38-flash-next) `D8E4` | the experts and the n-gram table from the disk, a tier lent the cache, the prompt streamed onto the card | 200.7 positions/s | 7.62 tokens/s after 100k | 182,272 |
| [16 GB](docs/results.md#a-16-gb-card) | 58 GB | 28 cores | NVMe, 3.6 GB/s | [Qwen 3.8 Flash-Next](docs/models.md#qwen-38-flash-next) `D8E4` | the experts from the disk, a 50 GB cache, the prompt streamed onto the card | 186.9 positions/s | 12.75 tokens/s after 100k | 192,512 |
| [16 GB](docs/results.md#a-16-gb-card) | 32 GB | 4 cores | NVMe, 5.7 GB/s | [GLM 5.3 Flash](docs/models.md#glm-53-flash) `D8E4` | the experts from the disk, a tier lent the cache, the prompt streamed onto the card | 102.6 positions/s | 2.94 tokens/s after 100k | 302,080 |
| [32 GB](docs/results.md#a-24-or-32-gb-card) | 160 GB | 28 cores | — | [GLM 5.3 Flash](docs/models.md#glm-53-flash) `D8E4` | every expert in RAM, a tier on the card, `experts_int8` | 72.1 positions/s | 9.86 tokens/s after 100k | 1,048,576 |
| [16 GB](docs/results.md#a-16-gb-card) | 62 GB | 4 cores | NVMe, 5.7 GB/s | [DeepSeek-V4.1-Flash](docs/models.md#deepseek-v41-flash) `D8E4` | the experts from the disk, a tier on the card, the prompt streamed onto the card | 46.4 positions/s | 3.69 tokens/s after 100k | 1,048,576 |
| [32 GB](docs/results.md#a-24-or-32-gb-card) | 188 GB + 1.5 TB PMem | 48 cores | PMem, a socket's each | [DeepSeek-V4.1-Flash](docs/models.md#deepseek-v41-flash) `D8E4` | the experts from each socket's PMem, a CPU worker a socket, the prompt streamed onto the card | 38.1 positions/s | 9.12 tokens/s after 100k | 1,048,576 |
| [2 × 32 GB](docs/results.md#two-cards-or-more) | 384 GB | 48 cores | NVMe (n-gram tables) | [DeepSeek-V4.1-Flash](docs/models.md#deepseek-v41-flash) `D8E4` | every expert in RAM, a 23 GB tier on each card | 29.5 positions/s | 13.1 tokens/s after 1k | 4,096 as run |
<!-- /rates -->

Several conversations at once are served too (`multi_user` "yes") by the Qwen MoE models, Qwen 3.8 Flash-Next, GLM 5.3
Flash and DeepSeek-V4.1-Flash, usually at around 1.6-1.8× one conversation's tokens a second together, and about 2× for the
35B and Flash-Next on two cards, each card a tier of its own — each model's, and on which machine, in
[`docs/results.md`](docs/results.md#several-conversations-at-once).

Every model measured on each kind of machine, and how: [`docs/results.md`](docs/results.md#which-model-for-your-machine);
every machine one model was measured on, its packs and its notes: [`docs/models.md`](docs/models.md). A model whose config
names no setup chooses its own when the server starts, by trying it on the card: where its experts go, how much of the
card holds the ones used most, the context the card has room for ([`docs/config.md`](docs/config.md)).

**New in v2.0.0**: [`docs/release_logs/v2.md`](docs/release_logs/v2.md); the 1.x releases:
[`docs/release_logs/v1.md`](docs/release_logs/v1.md); every 0.x release before them:
[`docs/release_logs/v0.md`](docs/release_logs/v0.md).

## Platforms

- **Runs on:** Linux with an AMD card (ROCm 7 or later: the MI50, the MI100 on and the Radeons of RDNA4; ROCm 6 for
  the MI50 too), an NVIDIA card (CUDA 12)
  or OpenCL, or the CPU alone (AVX2 or
  AVX-512, or SSE4.2, much slower, without AVX2); Windows with an NVIDIA card; and, experimentally, an Android phone's Arm cores
  ([`docs/android.md`](docs/android.md)). Each machine it was measured on is in the table above.
- **Not yet tested:** AMD's MI100, MI200s and MI300s and the Radeons before RDNA3 (RDNA3 has run on AMD's own family);
  NVIDIA's B300, and its cards before Pascal; Intel's GPUs and other integrated GPUs; Windows' prebuilt libraries,
  and in them AMD's own family for the Radeon RX 9060 and 9070, which no card has run on Windows.
- **Not supported:** macOS.

In full — what was checked on each, and what is not yet: [`docs/platforms.md`](docs/platforms.md).

Pictures and videos are read by the Qwen models and GLM 5.3 Flash (v0.7.0: [`docs/release_logs/v0.md`](docs/release_logs/v0.md#v070)), pictures by DeepSeek-V4.1-Flash (v0.17.0: [`docs/users.md`](docs/users.md#3-serve-it-and-chat)); Ministral 3 reads neither.
Every model calls the tool, a Lisp REPL on the machine, in its own trained format (v0.9.0: [`docs/users.md`](docs/users.md#the-models-tool)).
Pictures are made from a prompt by Qwen-Image 2.1, a server's model of its own (v0.10.0: [`docs/users.md`](docs/users.md#a-picture-model-qwen-image-21)).
A model's tool draws with the picture model, opens subagents and keeps skills of its own; a dense Qwen model's layers split over AMD cards (v0.11.0: [`docs/tools.md`](docs/tools.md), [`docs/config.md`](docs/config.md)).

## Quick start

Three ways in; each ends with the chat in your browser.

### Linux: a container (recommended)

```bash
curl -fsSL https://raw.githubusercontent.com/eval-apply-labs/SiLVANN/HEAD/docker/setup.sh | bash
```

Where there is no `curl` (Debian's netinstall has only `wget`): `wget -qO- https://raw.githubusercontent.com/eval-apply-labs/SiLVANN/HEAD/docker/setup.sh | bash`.

It sets SiLVANN up in a rootless container for your card — AMD, NVIDIA, or none — says what the machine is missing if
anything is, asks for a Brave Search API key so the model can search the web (Enter skips it), and starts it. Then open
the address it prints — http://silvann.localhost:8080, or the next free port where 8080 is taken: in **Options**,
**Download models** fetches a model and **start** runs it ([`docs/ui.md`](docs/ui.md)). To read MP4 and other video
files, run [`docker/install_nonfree.sh`](docker/README.md#set-it-up) once after it. In the container the model's tool reaches one folder of yours, `~/SiLVANN` — the models,
the conversations, and the workspace where you put what it should read — and nothing else of the machine
([why](docs/local_ai.md#container-first)). Updating, stopping, and the commands by hand:
[`docker/README.md`](docker/README.md).

### Windows and Linux: the portable app

No installer and no command line: from the [latest release](https://github.com/eval-apply-labs/SiLVANN/releases/latest),
download `silvann_portable_x64.zip` and unzip it anywhere — a folder of yours, a USB drive. It holds four folders:
`windows\`, `linux/`, `data/` and `update\`, whose `windows.exe` and `linux.sh` put a newer release in place. On
Windows double-click `windows\SiLVANN.exe`; on Linux (64-bit x86) run `linux/SiLVANN.sh`. The chat opens in a window of its own and asks, the first time, for this machine's account — a
name and a password of your own, which you then sign in with; in **Options**, **Download models** fetches a model and
**start** runs it. Each system's folder carries its own Python and the libraries for every card the families list, so a
card needs only its driver, and without one the CPU runs the models. The models and conversations stay in `data/`, the
two systems' together: one USB drive carries them from one machine to another, Windows or Linux. Closing the window
saves them and ends everything it started ([`docs/users.md`](docs/users.md#the-portable-app-on-windows-and-linux)).
`SiLVANN.exe` and its libraries are signed by Eval Apply Consulting LTD, and Windows 11's Smart App Control lets them
run.

### Windows: the installer

You need Python 3.11 to 3.14, Git and your card's driver; if Python or Git is missing, `winget install -e --id
Python.Python.3.12` and `winget install -e --id Git.Git`, then open a new PowerShell. In PowerShell — your own, not an
administrator's, which starts in Windows' own folder — in the folder SiLVANN should go under:

```powershell
curl.exe -fsSLO https://raw.githubusercontent.com/eval-apply-labs/SiLVANN/HEAD/install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

The installer ends by asking for this machine's account: a name and a password of your own, SiLVANN's sign-in. Then,
in a new PowerShell (the `silvann` command is on the path from there), `silvann ui`: the chat opens at
http://localhost:8090 and you sign in; in **Options**, **Download models** fetches a model and **start** runs it. To update,
`silvann update`; the models and the conversations stay.

The libraries GitHub built for the release are signed by Eval Apply Consulting LTD from v1.0.0, and Windows 11's Smart
App Control lets them load. Libraries built on the PC are not signed: where Smart App Control is on, some PCs let them
load and others do not. `.\install.ps1 -FromSource` builds them on the PC, with Visual Studio's Build Tools and their
Clang tools, and CUDA's toolkit for an NVIDIA card ([`docs/users.md`](docs/users.md#on-windows), which has the line that
installs them).
On Windows the model's shell starts switched off ([`docs/tools.md`](docs/tools.md#where-the-models-commands-reach)).

### Linux, from source

One line builds SiLVANN in `./silvann` for this machine's CPU and card, installs nothing system-wide, asks for no
system password, and leaves a `silvann` command. It ends by asking for this machine's account — a name and a password
of your own, SiLVANN's sign-in ([`docs/users.md`](docs/users.md#several-people-on-one-server-a-user-each)); `silvann ui`
then opens the chat at http://localhost:8090, where you sign in and **Options** downloads a model and starts it:

```bash
curl -fsSL https://raw.githubusercontent.com/eval-apply-labs/SiLVANN/HEAD/install.sh | bash
silvann ui
```

`silvann help` lists the rest; `silvann update` updates, and the models and the conversations stay. The compilers a
card needs, building by hand, and keeping the models on another drive: [`docs/users.md`](docs/users.md).

### The Lisp, at a prompt

Each install also leaves two REPLs that need no model and no server — in the container, `podman exec -it silvann` before
them:

```bash
silvann_base_repl      # the interpreter's own Lisp: (+ 1 2), (defun (sq x) (* x x)), a file, or another program's pipe
silvann_tools_repl     # the model's tool at your prompt: its commands, skills and kept definitions, in the same workspace
```

`silvann_base_repl` boots the Eval-Apply Generalized Interpreter on the CPU in a fraction of a second and keeps it up
between forms, so another program can drive it as it would `java`
([`docs/developers.md`](docs/developers.md#the-interpreter-at-a-prompt)). `silvann_tools_repl` runs the forms a model
writes, and asks you what the model would ask its user
([`docs/tools.md`](docs/tools.md#the-same-repl-at-your-prompt)).

### If you get stuck

An AI assistant can walk you through it. Paste this into one:

```text
Help me install SiLVANN, a program that runs large language models on my own machine. Read its instructions first:
https://raw.githubusercontent.com/eval-apply-labs/SiLVANN/HEAD/README.md and, on Linux,
https://raw.githubusercontent.com/eval-apply-labs/SiLVANN/HEAD/docker/README.md. Then ask me to run these commands one
at a time and paste what they print, and from what they show tell me what to do next, using only the commands in those
instructions and saying what each one does before I run it:
uname -a; cat /etc/os-release; podman --version; docker --version; nvidia-smi -L; ls /dev/kfd; id -nG; free -g
```

### Where to read on

- Every setting a model boots with, and each model's options: [`docs/config.md`](docs/config.md).
- The model's tool, and adding your own commands to it: [`docs/tools.md`](docs/tools.md).
- The experts read from the disk, and a model split over several machines: [`docs/users.md`](docs/users.md).
- Every measurement: [`docs/results.md`](docs/results.md).
- How it is built, and how a model or a silicon is added: [`docs/developers.md`](docs/developers.md); the interpreter's
  Lisp and the tool's, and where they part: [`docs/two_evaluators.md`](docs/two_evaluators.md); every verb a program can
  say, a package, an object and a verb at a time, written from the source's comments: [`docs/reference.md`](docs/reference.md).
- The concepts it is built on, the interpreter and the library and the Lisp lineage:
  [`docs/concepts.md`](docs/concepts.md); what inspired the design, meaning as a negotiation and the weights as a
  frozen map: [`docs/inspiration.md`](docs/inspiration.md); how the weights are packed:
  [`docs/compression.md`](docs/compression.md).
- Where the design could go next: [`docs/directions.md`](docs/directions.md).
- Why a model on your own machine matters: [`docs/local_ai.md`](docs/local_ai.md).

## What is here

```
install.sh          fetches, builds and installs the `silvann` command — the one-line install on Linux
install.ps1         the same on Windows, with the libraries the release was built with
scripts/            build.sh, build.py — the engine built into lib/, on Linux, on Windows; build.ps1 the libraries
                    built on a PC; requirements*.txt the Python packages; install_nonfree.ps1 PyAV on Windows
docker/             SiLVANN in a container: setup.sh, which sets up a published image, and the Dockerfiles they are built from
engine/src/         the interpreter (engine, sys), the library (nn), the models (ai_qwen_3, ai_z__glm_5_3, ai_qwen_image,
                    ai_deepseek_4), silicon_families/ — one folder a kind of silicon, what it answers for the library —
                    and operating_systems/ — one folder a system, what it answers for the engine
runtime/            the Python side: a model folder booted onto the machine, conversations, the chat framing
lisp/               each model family's program, in Lisp — a model folder carries its family's in its own lisp/, a folder
                    for each release that changed it
silvann_core.py     download-model · check-model · list-models · hf-token
start_silvann_server.py, silvann_ui.py, silvann_cli.py     the server, the chat in a browser, the chat in a terminal
silvann_base_repl.py   the interpreter at a prompt with no model — or another program's, through a pipe
silvann_tools_repl.py  the model's tool at your prompt: the commands, skills and kept definitions the models use
models/             where downloaded models go
skills/             commands for the model's tool, a folder each — docs/tools.md says how to add yours
docs/               users.md — running it; ui.md — the chat in the browser; config.md — a model's settings; tools.md — the model's tool and your own
                    commands; models.md — every model and what it needs; results.md — every measurement;
                    developers.md — how it is built, adding a model or a silicon;
                    concepts.md — the concepts it is built on; inspiration.md — what inspired it;
                    compression.md — how the weights are packed;
                    directions.md — where it could go; local_ai.md — why AI on your own machine;
                    release_logs/v2.md, v1.md and v0.md — what each release brought, newest first
```

## Contact

Questions, ideas and results from your own machine go in this repository's **Discussions** tab; bugs go in
**Issues**. For anything you would rather not post in public, write to **admin@evalapply.co.uk**.

## Contributing

Reports from hardware we have not tried, bug reports and fixes are all welcome — see `CONTRIBUTING.md`. Pull
requests are made under the Contributor License Agreement in `CLA.md`, which a bot asks you to accept once.

## Licence

The engine is AGPL-3.0 (`LICENSE`), with an additional permission to convey it linked with NVIDIA's CUDA runtime
(`ATTRIBUTION.md` §1). Third-party notices are in `ATTRIBUTION.md`, an image built from `docker/`'s (§6) and the prebuilt Windows
libraries' (§7) among them. The model weights
keep their authors' licences.
