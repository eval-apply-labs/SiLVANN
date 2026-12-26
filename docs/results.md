# Results

Every number on this page was measured, and every row names the version it was measured with. Each table has the same
columns: the card (its memory, and which card), the RAM the process was held to, the CPU, the disk where the experts are
read from it, the model's setup, how fast it reads a prompt (prefill) and answers after one (decode — after the length
the row names, 100,000 positions where the context holds them), the longest conversation the setup holds, and the
version. A model's own page has every machine it was measured on: [`models.md`](models.md).

## Which model for your machine

Find your machine — the card, then the RAM, then the CPU — and the model that suits it; each row links the section below
with every model measured on that kind of machine, and the model's own page. The prompt is read in positions a second, the
answer after it in tokens a second, at 20k and at 100k positions ("—" where that length is not measured).

<!-- rates:lookup -->
| GPU | RAM | CPU | Disk | Model | Setup | Prefill<br>20k | Prefill<br>100k | Decode<br>20k | Decode<br>100k | Max context | Or |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [a phone](android.md) | 5.4 GB | 8 Arm cores | — | [Qwen 3.5 2B](models.md#qwen-35-2b) `D4` | Android (Termux), experimental | — | — | — | — | — | — |
| [none](results.md#no-graphics-card) | 62 GB | 4 cores | — | [MiniCPM5-15B-A2.5B](models.md#minicpm5-15b-a25b) `D8E4` | the CPU alone, the experts in RAM | 4.5 | — | 3.10 | — | — | Qwen 3.5 4B, the CPU alone in 8 GB |
| [4 GB](results.md#a-4-gb-card) | 8 GB | 4 cores | SATA SSD | [MiniCPM5-15B-A2.5B](models.md#minicpm5-15b-a25b) `D8E4` | the experts from the disk, no tier, using OpenCL | 15.6 | — | 7.44 | — | 100,352 | the same through CUDA: 29.8 positions/s, 9.54 tokens/s |
| [8 GB](results.md#an-8-gb-card) | 8 GB | 4 cores | NVMe, 5.7 GB/s | [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | the experts and the n-gram table from the disk, a tier lent the cache, the prompt streamed onto the card | — | 490.6 (90k) | — | 17.05 (90k) | 94,208 | Inkling 2 Mini with 16 GB of RAM |
| [8 GB](results.md#an-8-gb-card) | 16 GB | 4 cores | — | [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | the experts in RAM, a tier lent the cache, the prompt streamed onto the card | 320.5 | — | 22.41 | — | 258,048 | Qwen 3.6 35B-A3B, its experts in RAM and a tier on the card |
| [16 GB](results.md#a-16-gb-card) | 16 GB | 4 cores | — | [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | the experts in RAM, a tier lent the cache, the prompt streamed onto the card | 359.6 | 244.6 | 38.46 | 29.27 | 742,400 | Qwen 3.8 27B on the card |
| [16 GB](results.md#a-16-gb-card) | 62 GB | 4 cores | — | [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | the experts and the n-gram table in RAM, a tier lent the cache, the prompt streamed onto the card | 840.2 | 649.4 | 35.93 | 33.75 | 247,808 | — |
| [16 GB](results.md#a-16-gb-card) | 12 GB | 4 cores | NVMe, 5.7 GB/s | [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | the experts and the n-gram table from the disk, a tier lent the cache, the prompt streamed onto the card | 286.0 | 270.1 | 8.13 | 6.66 | 126,976 | the 122B from the disk |
| [16 GB](results.md#a-16-gb-card) | 58 GB | 28 cores | NVMe, 3.6 GB/s | [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | the experts from the disk, a 50 GB cache, the prompt streamed onto the card | 255.0 | 270.4 | 13.49 | 13.28 | 137,216 | — |
| [16 GB](results.md#a-16-gb-card) | 32 GB | 4 cores | NVMe, 5.7 GB/s | [ERNIE 5.5 Flash Preview](models.md#ernie-55-flash-preview) `D8E4` | the experts from the disk, a tier on the card | 216.1 | 199.7 | 4.96 | 4.97 | 120,832 | GLM 5.3 Flash: 102.6 positions/s, 2.94 tokens/s |
| [32 GB](results.md#a-24-or-32-gb-card) | 384 GB (DDR4-2666) | 48 cores | — | [ERNIE 5.5 Flash Preview](models.md#ernie-55-flash-preview) `D8E4` | every expert in RAM, a tier on the card, the prompt streamed onto the card | 130.2 | 109.1 | 11.27 | 10.83 | 1,048,576 | DeepSeek-V4.1-Flash, given RAM for its experts |
| [16 GB](results.md#a-16-gb-card) | 62 GB | 4 cores | NVMe, 5.7 GB/s | [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | the experts from the disk, a tier on the card, the prompt streamed onto the card | 103.0 | 92.6 | 3.14 | 3.46 | 768,000 | — |
| [32 GB](results.md#a-24-or-32-gb-card) | 384 GB (DDR4-2666) | 48 cores | NVMe (n-gram tables) | [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | every expert in RAM, a CPU worker a socket, a 15.75 GB tier, the prompt streamed onto the card, the n-gram tables from the disk | 90.5 | 81.5 | 12.09 | 12.13 | 1,048,576 | — |
<!-- /rates -->

- **The low end** — a mini PC, an old desktop, no card or a 4 GB one: MiniCPM5-15B-A2.5B, its experts in RAM or read
  from the disk — 3.2 tokens a second on four cores alone after 20k, 9.5 with a 4 GB card and 8 GB of RAM; in less RAM
  the 4B on the CPU, or on an integrated GPU through OpenCL 1.2, which should be faster than its CPU and leaves the CPU's
  cores free — not yet measured on one.
- **An 8 GB card**: Qwen 3.6 35B-A3B, the dense part on the card and the experts in RAM.
- **The middle** — a gaming PC, a 16 GB card, 16 GB of RAM or more and a fast NVMe drive: Qwen 3.8 Flash-Next, its experts
  read from the disk into RAM — after 100k 7.9 tokens a second with 16 GB, 12.2 with 58 GB; with 32 GB 1.30× the 122B's
  tokens a second and 1.45× its prompt; or Qwen 3.5 122B-A10B the same way; or GLM 5.3 Flash from the disk, slower, with
  as little as 14 GB.
- **The card alone**: Qwen 3.8 27B, the whole model on a 16 GB card.
- **Two 16 GB cards**: Qwen 3.6 35B-A3B, every layer over both and a tier of its experts on each — faster than one of
  the cards at a long context (after 100k, 30.5 tokens a second against 25.9), slower by about a tenth after a short
  prompt.
- **The top end** — a 32 GB card and a server's memory: GLM 5.3 Flash with every expert in RAM; DeepSeek-V4.1-Flash beside
  two processors, every expert in RAM and a worker on each socket, the prompt on the card —
  or over two cards.

## By machine

### A phone

Experimental: an Android phone's Arm cores under Termux, the model in its RAM — [`android.md`](android.md) says how, and
what is not there yet.

<!-- rates:machine phone -->
| Model | GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen 3.5 2B](models.md#qwen-35-2b) `D4` | none | 5.4 GB | Snapdragon G3x Gen 1 (8 Arm cores) | — | Android (Termux), `SILVANN_ARM_INT8=1` | 15.2-15.9 positions/s | 8.02-9.60 tokens/s after 163 | — | main |
| [Qwen 3.5 2B](models.md#qwen-35-2b) `D4` | none | 5.4 GB | Snapdragon G3x Gen 1 (8 Arm cores) | — | Android (Termux), exact | 14.7-18.0 positions/s | 4.21-5.36 tokens/s after 163 | — | main |
<!-- /rates -->

### No graphics card

The CPU alone: the model in RAM, or its experts read from the disk.

<!-- rates:machine none -->
| Model | GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen 3.5 2B](models.md#qwen-35-2b) `D4` | none | 125 GB | Xeon E5-2680 v4, 4 threads | — | the CPU alone | 26.4 positions/s | 7.55-7.64 tokens/s after 163 | — | main |
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D8` | none | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the CPU alone | 51.4 positions/s | 11.7 tokens/s after 550 | — | v0.22.0 |
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D4` | none | 62 GB | Xeon W-2123 (4 cores) | — | the CPU alone | 18.9 positions/s | 7.95 tokens/s after 8k | 8,320 | v0.22.0 |
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D8` | none | 8 GB | Xeon W-2123 (4 cores) | — | the CPU alone | 10.4 positions/s | 3.46 tokens/s after 32k | 32,768 | v1.8.1 |
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D8` | none | 8 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the CPU alone | 25.1 positions/s | 5.89 tokens/s after 32k | 32,768 | v1.8.1 |
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D8` | none | 8 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the CPU alone | 51.5 positions/s | 10.52 tokens/s after 2k | 32,768 | v1.8.1 |
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D4` | none | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the CPU alone | 55.3 positions/s | 17.8 tokens/s after 550 | — | v0.22.0 |
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D8` | none | 251 GB | Xeon E5-2680 v4, 4 threads | — | the CPU alone | 9.8 positions/s | 2.3 tokens/s after 550 | — | v0.22.0 |
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D4` | none | 251 GB | Xeon E5-2680 v4, 4 threads | — | the CPU alone | 10.1 positions/s | 4.0 tokens/s after 550 | — | v0.22.0 |
| [MiniCPM5-15B-A2.5B](models.md#minicpm5-15b-a25b) `D8E4` | none | 62 GB | Xeon W-2123 (4 cores) | — | the CPU alone, the experts in RAM, from a 20k checkpoint | 4.5 positions/s | 3.10 tokens/s after 20k | — | v3.0.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | none | 12 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array | the experts from the disk, 8 GB of them in RAM | 45-46 positions/s | 11.7-12.7 tokens/s after 1k | — | v0.20.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | none | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every expert in RAM | 65-68 positions/s | 16.1 tokens/s after 2k | — | v0.20.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | none | 62 GB | Xeon W-2123 (4 cores) | — | every expert in RAM | 28.0 positions/s | 8.7 tokens/s after 2k | — | v0.20.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | none | 60 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, `experts_int8` | 6.4 positions/s | 1.4 tokens/s after 1k | — | v0.21.2 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | none | 30 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, `experts_int8` | 6.8 positions/s | 1.2 tokens/s after 1k | — | v0.21.2 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | none | 60 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, `experts_int8` | 3.4 positions/s | 1.2 tokens/s after 1k | — | v0.21.2 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | none | 30 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, `experts_int8` | 3.1 positions/s | 0.7 tokens/s after 1k | — | v0.21.2 |
<!-- /rates -->

### A 4 GB card

<!-- rates:machine 4 -->
| Model | GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|---|
| [MiniCPM5-15B-A2.5B](models.md#minicpm5-15b-a25b) `D8E4` | 4 GB · RTX 5060 Ti, 3.9 GB free | 8 GB | Xeon W-2123 (4 cores) | SATA SSD | the experts from the disk, no tier (`auto`), from a 20k checkpoint | 29.8 positions/s | 9.54 tokens/s after 20k | 100,352 | v2.0.0 |
<!-- /rates -->

### An 8 GB card

<!-- rates:machine 8 -->
| Model | GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|---|
| [Ministral 3 14B](models.md#ministral-3-14b) `D4` | 8 GB · RTX 5060 Ti, 7.8 GB free | 32 GB | Xeon W-2123 (4 cores) | — | on the card | 948 positions/s | 40.4 tokens/s after 2.6k | 4,096 | v0.20.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 8 GB · RTX 5060 Ti, 7.8 GB free | 16 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (3.9 GB), 4,096 rows a slice (`auto`) | 281.0 positions/s | 17.01 tokens/s after 100k | 260,096 | v3.0.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 8 GB · RTX 5060 Ti, 7.8 GB free | 16 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a tier lent the cache's unreached rows, 4,096 rows a slice (`auto`) | 320.5 positions/s | 22.41 tokens/s after 20k | 258,048 | v4.0.1 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 8 GB · RTX 5060 Ti, 7.8 GB free | 32 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 1.75 GB tier | 94.9 positions/s | 14.34 tokens/s after 100k | 262,144 | v0.22.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 8 GB · RTX 5060 Ti, 7.8 GB free | 32 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 4 GB tier | 164 positions/s | 52.2 tokens/s after 2k | — | v0.21.0 |
| [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | 8 GB · MI50 16 GB, 8 GiB held | 8 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows (0.9 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 260.8 positions/s | 14.60 tokens/s after 2k | 47,104 | v4.0.0 |
| [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | 8 GB · RTX 5060 Ti 16 GB, 7.5 GiB held | 8 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk, a tier lent the cache's unreached rows (1.8 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 417.7 positions/s | 15.11 tokens/s after 90k | 94,208 | v3.0.0 |
| [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | 8 GB · RTX 5060 Ti 16 GB, 7.5 GiB held | 8 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows, the prompt 1,024 positions a step, streamed onto the card 16,384 rows a slice (`auto`) | 728.7 positions/s | 19.09 tokens/s after 20k | 48,128 | v4.0.0 |
| [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | 8 GB · RTX 5060 Ti 16 GB, 7.5 GiB held | 8 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows, the prompt 1,024 positions a step, streamed onto the card 4,096 rows a slice (`auto`: 16,384 halved for the context) | 490.6 positions/s | 17.05 tokens/s after 90k | 94,208 | v4.0.1 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 8 GB · RTX 5060 Ti, 8 GB held | 32 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | the experts from the disk | 19.0 positions/s | 7.8 tokens/s after 1k | 33,792 | v0.19.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 8 GB · MI50 16 GB, 8 GiB held | 16 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts from the disk, a 10 GB cache (`auto`) | 54.1 positions/s | 6.80 tokens/s after 2k | 29,696 | v1.8.1 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 8 GB · MI50 16 GB, 8 GiB held | 128 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, no tier; the n-gram table in RAM (`auto`) | 70.6 positions/s | 12.81 tokens/s after 2k | 40,960 | v0.29.0 |
<!-- /rates -->

### A 12 GB card

<!-- rates:machine 12 -->
| Model | GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 12 GB · RTX 5060 Ti, 11.6 GB free | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 6.75 GB tier | 113 positions/s | 51.8 tokens/s after 2k | — | v0.11.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 12 GB · MI50 32 GB, 20 GiB held | 60 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, `experts_int8` | 8.2 positions/s | 2.7 tokens/s after 1k | — | v0.21.2 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 12 GB · MI50 32 GB, 20 GiB held | 30 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, `experts_int8` | 7.7 positions/s | 2.4 tokens/s after 1k | — | v0.21.2 |
<!-- /rates -->

### A 16 GB card

<!-- rates:machine 16 -->
| Model | GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|---|
| [Ministral 3 14B](models.md#ministral-3-14b) `D4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | on the card | 952 positions/s | 40.4 tokens/s after 2.6k | — | v0.20.0 |
| [Ministral 3 14B](models.md#ministral-3-14b) `D8` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | on the card | 868 positions/s | 25.9 tokens/s after 2.6k | 8,192 | v0.20.0 |
| [Ministral 3 14B](models.md#ministral-3-14b) `D4` | 16 GB · RTX 5070 Ti | 32 GB | Ryzen 7 5800X (8 cores) | — | on the card | 1,682 positions/s | 59.0 tokens/s after 2.6k | — | v0.11.0 |
| [MiniCPM5-15B-A2.5B](models.md#minicpm5-15b-a25b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | every expert on the card (`experts_from` `card`) | 431.9 positions/s | 72.05 tokens/s after 20k | 442,368 | v2.0.0 |
| [MiniCPM5-15B-A2.5B](models.md#minicpm5-15b-a25b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, no tier (`auto` at the model's whole length) | 45.1 positions/s | 22.86 tokens/s after 20k | 524,288 | v2.0.0 |
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 16 GB · RTX 5060 Ti | 16 GB | Xeon W-2123 (4 cores) | — | on the card, the context the card holds | 221.3 positions/s | 14.32 tokens/s after 35k | 35,840 | v0.22.0 |
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | — | on the card | 552-553 positions/s | 23.8-23.9 tokens/s after 2k | 35,840 | v0.24.0 |
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | on the card | 486 positions/s | 22.2 tokens/s after 6k | 35,840 | v0.20.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · RTX 5060 Ti | 16 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (11.3 GB), 4,096 rows a slice (`auto`) | 325.5 positions/s | 32.68 tokens/s after 100k | 742,400 | v3.0.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · RTX 5060 Ti | 16 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (11.3 GB), 4,096 rows a slice (`auto`) | 244.6 positions/s | 29.27 tokens/s after 100k | 742,400 | v4.0.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · MI50 | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (12.7 GB) | 150.8-151.7 positions/s | 36.65-36.99 tokens/s after 2k | 833,536 | v1.8.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · MI50 | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (12.7 GB) | 101.6 positions/s | 31.92 tokens/s after 20k | 833,536 | v1.8.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · MI50 | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (12.7 GB) | 64.6 positions/s | 24.05 tokens/s after 100k | 833,536 | v1.8.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · MI50 | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (11.7 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 281.2 positions/s | 29.41 tokens/s after 2k | 772,096 | v4.0.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · MI50 | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (11.7 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 255.3 positions/s | 27.37 tokens/s after 20k | 772,096 | v4.0.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · MI50 | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (11.7 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 120.5 positions/s | 22.02 tokens/s after 100k | 772,096 | v4.0.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · MI50 | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 168.3-168.6 positions/s | 39.87-40.71 tokens/s after 2k | 119,808 | v1.8.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · MI50 | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 106.3-106.4 positions/s | 33.87-34.04 tokens/s after 20k | — | v1.8.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 16 GB · RTX 5060 Ti | 16 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a tier lent the cache's unreached rows (11.3 GB), 4,096 rows a slice (`auto`) | 359.6 positions/s | 38.46 tokens/s after 20k | 742,400 | v4.0.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, an 11.75 GB tier | 194 positions/s | 59.4 tokens/s after 2k | 32,768 | v0.21.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 9.5 GB tier | 195-206 positions/s | 61.1-61.4 tokens/s after 2k | 262,144 | v0.24.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 9.5 GB tier | 185-204 positions/s | 60.6-61.3 tokens/s after 2k | 262,144 | v0.24.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 9.5 GB tier | 128.9 positions/s | 15.29 tokens/s after 100k | 262,144 | v0.24.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 9.5 GB tier | 125.8 positions/s | 15.21 tokens/s after 100k | 262,144 | v0.24.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 9.5 GB tier | 207 positions/s | 32.4 tokens/s after 32k | 262,144 | v0.21.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 28 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, an 8 GB tier | 174 positions/s | 59.0 tokens/s after 2k | — | v0.21.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, no tier | 61.3 positions/s | 29.4 tokens/s after 2k | — | v0.20.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5070 Ti | 32 GB | Ryzen 7 5800X (8 cores) | — | the experts in RAM, an 11 GB tier | 155 positions/s | 68.3 tokens/s after 2k | — | v0.11.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5070 Ti, natively on Windows | 32 GB | Ryzen 7 5800X (8 cores) | — | the server's setup | — | 48 tokens/s in the chat | — | v0.21.2 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · MI50 | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a 9 GB tier, the prompt streamed onto the card 4,096 rows a slice (`auto`) | 111.3 positions/s | 29.75 tokens/s after 100k | 262,144 | v4.0.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · MI50 | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a 9 GB tier, the prompt streamed onto the card 4,096 rows a slice (`auto`) | 420.2 positions/s | 45.38 tokens/s after 2k | 262,144 | v4.0.0 |
| [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | 16 GB · MI50 | 56 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts and the n-gram table in RAM, a 0.25 GB tier lent the cache's unreached rows (5.0 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 409.0 positions/s | 26.50 tokens/s after 2k | 261,120 | v4.0.0 |
| [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts and the n-gram table in RAM, a tier lent the cache's unreached rows (4.7 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 649.4 positions/s | 33.75 tokens/s after 100k | 247,808 | v4.0.0 |
| [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts and the n-gram table in RAM, an 11 GB tier, the prompt streamed onto the card 4,096 rows a slice (`auto` at a context of 17,288) | 620.1 positions/s | 51.78 tokens/s after 16k | 17,288 | v3.0.0 |
| [Qwen 4 35B-A3B](models.md#qwen-4-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts and the n-gram table in RAM, a tier lent the cache's unreached rows (4.7 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 840.2 positions/s | 35.93 tokens/s after 20k | 247,808 | v4.0.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 30 GB cache | 17.6 positions/s | 5.65 tokens/s after 100k | 110,000 | v0.22.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk (`auto`) | 20.1-20.2 positions/s | 8.03 tokens/s after 2k | 110,000 | v0.24.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 6.75 GB tier (`auto`) | 61.9-62.5 positions/s | 16.14-16.27 tokens/s after 2k | 110,000 | v0.24.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 6.75 GB tier (`auto`) | 39.9 positions/s | 8.17 tokens/s after 100k | 110,000 | v0.24.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk (`auto`) | 17.0 positions/s | 5.42 tokens/s after 100k | 110,000 | v0.24.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 16 GB · RTX 5060 Ti | 28 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | the experts from the disk | 18.8 positions/s | 7.5 tokens/s after 1k | — | v0.19.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 16 GB · RTX 5060 Ti | 61 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 7.75 GB tier | 56.2 positions/s | 15.9 tokens/s after 2k | 32,768 | v0.21.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk (`auto`) | 29.2-29.4 positions/s | 10.61-10.64 tokens/s after 2k | — | main |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk (`auto`) | 55.2 positions/s | 10.04 tokens/s after 100k | 196,608 | v1.8.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 14 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk (`auto`), from a 100k checkpoint | 42.6 positions/s | 7.89 tokens/s after 100k | 196,608 | v1.8.1 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 12 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows, the prompt 1,024 positions a step, streamed onto the card 16,384 rows a slice (`auto`) | 270.1 positions/s | 6.66 tokens/s after 100k | 126,976 | v4.0.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 16 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk, the prompt a chunk at a time (`stream` false) | 53.7 positions/s | 8.24 tokens/s after 100k | 196,608 | v1.9.2 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 16 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk, the prompt streamed onto the card 4,096 rows a slice (`auto`) | 137.7 positions/s | 8.77 tokens/s after 20k | 175,104 | v1.9.3 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 16 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk, the prompt a chunk at a time (`stream` false) | 69.6 positions/s | 8.90 tokens/s after 20k | 196,608 | v1.9.2 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts from the disk, a 50 GB cache (`auto`), from a 100k checkpoint | 31.8 positions/s | 12.15 tokens/s after 100k | 205,824 | v1.8.1 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts and the n-gram table from the disk, a 50 GB cache, a 0.25 GB tier lent the cache's unreached rows (3.1 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 270.4 positions/s | 13.28 tokens/s after 100k | 137,216 | v4.0.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts from the disk, a 50 GB cache, the prompt a chunk at a time (`stream` false) | 54.1 positions/s | 12.31 tokens/s after 100k | 205,824 | v1.9.1 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts from the disk, a 50 GB cache, a 0.25 GB tier lent the cache's unreached rows (4.4 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 206.1 positions/s | 15.43 tokens/s after 20k | 192,512 | v1.13.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts from the disk, a 50 GB cache, the prompt a chunk at a time (`stream` false) | 73.3 positions/s | 14.31 tokens/s after 20k | 205,824 | v1.9.1 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 32 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts from the disk, a 24 GB cache (`auto`), from a 100k checkpoint | 29.2 positions/s | 11.57 tokens/s after 100k | 205,824 | v1.8.1 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 16 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts from the disk, a 10 GB cache (`auto`) | 54.4 positions/s | 6.63 tokens/s after 2k | 205,824 | v1.8.1 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk (`auto`) | 68.5 positions/s | 10.91 tokens/s after 100k | 196,608 | v1.8.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 9.5 GB tier | 28.6 positions/s | 12.66-12.73 tokens/s after 2k | — | main |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, a 9.5 GB tier (`auto`) | 83.8 positions/s | 18.22-18.25 tokens/s after 2k | — | main |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 32 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array | the experts from the disk (`auto`) | 37.3-38.0 positions/s | 11.82-11.84 tokens/s after 2k | — | main |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a 10 GB tier (`auto`) | 81.0-82.2 positions/s | 21.37-21.55 tokens/s after 2k | — | main |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · RTX 5060 Ti | 12 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows, the prompt 1,024 positions a step, streamed onto the card 16,384 rows a slice (`auto`) | 286.0 positions/s | 8.13 tokens/s after 20k | 126,976 | v4.0.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts and the n-gram table from the disk, a 50 GB cache, a 0.25 GB tier lent the cache's unreached rows (3.1 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 255.0 positions/s | 13.49 tokens/s after 20k | 137,216 | v4.0.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 14 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, the next layer's read ahead, `experts_int8` | 9.1 positions/s | 2.21 tokens/s after 100k | 110,000 | v0.22.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 0.5 GB tier lent the cache's unreached rows (4.4 GB), `experts_int8` | 14.2 positions/s | 2.98 tokens/s after 100k | 430,080 | v1.8.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 0.5 GB tier lent the cache's unreached rows (3.1 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 102.6 positions/s | 2.94 tokens/s after 100k | 302,080 | v1.9.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 16 GB | Xeon W-2123 (4 cores) | NVMe array (4 drives) | the experts from the disk, a 12 GiB cache, the next layer's read ahead, `experts_int8` | — | 2.31 tokens/s after 256 | 32,768 | v0.22.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk (`auto`), `experts_int8` | 8.6-8.7 positions/s | 3.65-3.68 tokens/s after 2k | 110,000 | v0.24.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk (`auto`), `experts_int8` | 8.2-8.7 positions/s | 2.51-2.94 tokens/s after 2k | 110,000 | v0.24.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk (`auto`), `experts_int8` | 9.3 positions/s | 2.90 tokens/s after 100k | 110,000 | v0.24.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 60 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | the experts from the disk, `experts_int8` | 10.8 positions/s | 3.1 tokens/s after 1k | — | v0.20.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | the experts from the disk, `experts_int8` | 11.0 positions/s | 2.3 tokens/s after 1k | — | v0.20.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · RTX 5060 Ti | 28 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | the experts from the disk, `experts_int8` | 11.1 positions/s | 2.2 tokens/s after 1k | — | v0.20.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · MI50 | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts from the disk on both sockets, a 0.5 GB tier lent the cache's unreached rows, the prompt streamed onto the card (`auto`) | 62.7 positions/s | 1.99 tokens/s after 20k | 344,064 | v1.9.1 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · MI50 | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | the experts from the disk on one socket, a 0.5 GB tier lent the cache's unreached rows (3.1 GB), the prompt streamed onto the card 4,096 rows a slice (named: `experts_from` `disk`, `sockets` 1, `card_experts_gb` 0.5, `stream` 4096) | 50.2 positions/s | 2.19 tokens/s after 100k | 302,080 | v4.0.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 16 GB · MI50 32 GB, 16 GiB held | 150 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every expert in RAM, a 1.5 GB tier, `experts_int8` | 49.6 positions/s | 9.2 tokens/s after 1k | 300,000 | v0.20.0 |
| [ERNIE 5.5 Flash Preview](models.md#ernie-55-flash-preview) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 0.25 GB tier, the prompt streamed onto the card 16,384 rows a slice (`auto`) | 199.7 positions/s | 4.97 tokens/s after 100k | 120,832 | v4.0.0 |
| [ERNIE 5.5 Flash Preview](models.md#ernie-55-flash-preview) `D8E4` | 16 GB · RTX 5060 Ti | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 0.25 GB tier, the prompt streamed onto the card 16,384 rows a slice (`auto`) | 216.1 positions/s | 4.96 tokens/s after 20k | 120,832 | v4.0.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 7.25 GB tier on the card, `experts_int8` | 8.4-8.5 positions/s | 4.20-4.25 tokens/s after 2k | — | v1.8.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 3.75 GB tier on the card, `experts_int8` | 7.1 positions/s | 3.61 tokens/s after 100k | 1,048,576 | v1.8.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 2 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`), `experts_int8` | 46.7 positions/s | 3.64 tokens/s after 100k | 1,048,576 | v1.9.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 2 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`) | 46.1 positions/s | 3.51 tokens/s after 100k | 1,048,576 | v1.9.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram tables from the disk, a 0.75 GB tier on the card — the slot for the prompt —, the prompt streamed onto the card 8,192 rows a slice (`auto`) | 92.6 positions/s | 3.46 tokens/s after 100k | 768,000 | v4.0.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts from the disk, a 50 GB cache of them in RAM, `experts_int8` | 8.2 positions/s | 2.53-2.56 tokens/s after 1k | — | v1.0.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · MI50 32 GB, 16 GiB held | 60 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, `experts_int8` | 9.8-11.0 positions/s | 2.3-2.8 tokens/s after 1k | — | v0.21.2 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · MI50 32 GB, 16 GiB held | 30 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, `experts_int8` | 7.4-7.6 positions/s | 2.4-2.6 tokens/s after 1k | — | v0.21.2 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · MI50 32 GB, 16 GiB held | 14 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, `experts_int8` | 7.1-7.7 positions/s | 1.4-1.8 tokens/s after 1k | — | v0.21.2 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 16 GB · RTX 5060 Ti | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | the experts and the n-gram tables from the disk, a 0.75 GB tier on the card — the slot for the prompt —, the prompt streamed onto the card 8,192 rows a slice (`auto`) | 103.0 positions/s | 3.14 tokens/s after 20k | 768,000 | v4.0.0 |
<!-- /rates -->

### A 24 or 32 GB card

<!-- rates:machine 32 -->
| Model | GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D8` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 964 positions/s | 75.8 tokens/s after 2k | — | v0.22.0 |
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 979 positions/s | 101.9 tokens/s after 2k | — | v0.22.0 |
| [Ministral 3 14B](models.md#ministral-3-14b) `D4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 162 positions/s | 42 tokens/s after 2.6k | — | v0.7.0 |
| [Ministral 3 14B](models.md#ministral-3-14b) `D8` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 158 positions/s | 30.6 tokens/s after 2.6k | — | v0.7.0 |
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 206 positions/s | 31.8 tokens/s after 2k | — | v0.20.0 |
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 69.1 positions/s | 21.3 tokens/s after 32k | — | v0.21.0 |
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 34.7 positions/s | 13.4 tokens/s after 100k | — | v0.21.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 32 GB · MI50 | 188 GB | 2× Xeon Gold 6252 (48 cores) | — | on the card | 110.6 positions/s | 35.66 tokens/s after 20k | 1,048,576 | v1.9.4 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 379 positions/s | 88 tokens/s after 2k | — | v0.21.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 132 positions/s | 54.8 tokens/s after 32k | — | v0.21.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, no tier | 116 positions/s | 32.1-32.8 tokens/s after 2k | — | v0.20.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a 4 GB tier, the prompt streamed | 450 positions/s | 37.6 tokens/s after 2k | — | v0.20.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 32 GB · MI50 | 8 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | the experts from the disk | 32 positions/s | 11.9 tokens/s after 1k | — | v0.3 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 32 GB · MI50 | 6 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | the experts from the disk | 31 positions/s | 10.2 tokens/s after 1k | — | v0.3 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, no tier | 48-50 positions/s | 12.7-15.4 tokens/s after 2k | — | v0.20.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 32 GB · MI50 | 80 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, a 24 GB tier | 91-94 positions/s | 25.0 tokens/s after 2k | — | v0.20.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 32 GB · MI50 | 32 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | the experts from the disk | 33.4 positions/s | 7.8 tokens/s after 1k | — | v0.20.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 32 GB · MI50 | 16 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | the experts from the disk | 31.2 positions/s | 5.6-5.9 tokens/s after 1k | — | v0.20.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 9 GB/s | the experts from the disk, a 30 GB cache, the next layer's read ahead, `experts_int8` | — | 3.31 tokens/s after 256 | 576 | v0.22.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 9 GB/s | the experts from the disk, an 8 GB cache, the next layer's read ahead, `experts_int8` | — | 2.18 tokens/s after 256 | 576 | v0.22.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 32 GB · MI50 | 160 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every expert in RAM, a 9.5 GB tier, `experts_int8` | 72.1 positions/s | 9.86 tokens/s after 100k | 1,048,576 | v0.22.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 32 GB · MI50 | 1.5 TB (PMem 100) | 2× Xeon Gold 6252 (48 cores) | — | every expert in RAM, a 9.75 GB tier, `experts_int8` | 50.6 positions/s | 10.59 tokens/s after 100k | 110,000 | v0.24.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 32 GB · MI50 | 1.5 TB (PMem 100) | 2× Xeon Gold 6252 (48 cores) | — | every expert in RAM, a 9.75 GB tier, `experts_int8` | 33.4-34.3 positions/s | 11.6-11.8 tokens/s after 2k | 110,000 | v0.24.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 32 GB · MI50 | 150 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every expert in RAM, a 17.75 GB tier, `experts_int8` | 54 positions/s | 10.8 tokens/s after 1k | 300,000 | v0.20.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 32 GB · MI50 | 128 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | the experts from the disk, `experts_int8` | 13.2 positions/s | 5.7 tokens/s after 1k | — | v0.3 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 32 GB · MI50 | 384 GB (DDR4-2133) | 2× Xeon Gold 6252 (48 cores) | — | every expert in RAM, an 8.5 GB tier lent the cache's unreached rows (11.0 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 122.2 positions/s | 13.56 tokens/s after 20k | 1,048,576 | v3.0.0 |
| [ERNIE 5.5 Flash Preview](models.md#ernie-55-flash-preview) `D8E4` | 32 GB · MI50 | 188 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every expert in RAM, a 6 GB tier, the prompt as rows of 128 streamed onto the card 1,024 rows a slice (`stream`) | 72.0-72.2 positions/s | 10.38-10.44 tokens/s after 3k | 4,096 as run | v3.0.0 |
| [ERNIE 5.5 Flash Preview](models.md#ernie-55-flash-preview) `D8E4` | 32 GB · MI50 | 188 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every expert in RAM, a 6 GB tier, the prompt as rows of 128 streamed onto the card 1,024 rows a slice (`stream`) | 51.5 positions/s | 9.24 tokens/s after 100k | 102,400 | v3.0.2 |
| [ERNIE 5.5 Flash Preview](models.md#ernie-55-flash-preview) `D8E4` | 32 GB · MI50 | 188 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every expert in RAM, a 6 GB tier, the prompt as rows of 128 | 37.0-37.6 positions/s | 10.09-10.49 tokens/s after 3k | 4,096 as run | v3.0.0 |
| [ERNIE 5.5 Flash Preview](models.md#ernie-55-flash-preview) `D8E4` | 32 GB · MI50 | 384 GB (DDR4-2666) | 2× Xeon Gold 6252 (48 cores) | — | every expert in RAM, a 7.5 GB tier on the card, the prompt streamed onto the card 16,384 rows a slice (`auto`), the decode after a 2,000-token warm decode | 109.1 positions/s | 10.83 tokens/s after 100k | 1,048,576 | v4.0.0 |
| [ERNIE 5.5 Flash Preview](models.md#ernie-55-flash-preview) `D8E4` | 32 GB · MI50 | 384 GB (DDR4-2666) | 2× Xeon Gold 6252 (48 cores) | — | every expert in RAM, a 7.5 GB tier on the card, the prompt streamed onto the card 16,384 rows a slice (`auto`), the decode after a 2,000-token warm decode | 130.2 positions/s | 11.27 tokens/s after 20k | 1,048,576 | v4.0.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 32 GB · MI50 | 1.5 TB (PMem 100) | 2× Xeon Gold 6252 (48 cores) | — | every expert in RAM, a CPU worker a socket, `experts_int8` | 27.6-29.5 positions/s | 10.9-11.6 tokens/s after 2k | 2,320 as run | v0.25.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 32 GB · MI50 | 188 GB + 1.5 TB PMem 100 (App Direct) | 2× Xeon Gold 6252 (48 cores) | PMem 100, a socket's each | the experts from each socket's PMem, a CPU worker a socket, a 17.75 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`), `experts_int8` | 39.6 positions/s | 6.30 tokens/s after 100k | 1,048,576 | v1.9.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 32 GB · MI50 | 384 GB (DDR4-2666) | 2× Xeon Gold 6252 (48 cores) | NVMe (the n-gram tables) | every expert in RAM, a CPU worker a socket, a 15.75 GB tier on the card, the prompt streamed onto the card 8,192 rows a slice, the n-gram tables from the disk (`sockets` 2 and `experts_from` `ram` named, the rest `auto`), the decode after a 2,000-token warm decode | 81.5 positions/s | 12.13 tokens/s after 100k | 1,048,576 | v4.0.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 32 GB · MI50 | 188 GB + 1.5 TB PMem 100 (App Direct) | 2× Xeon Gold 6252 (48 cores) | PMem 100, a socket's each | the experts from each socket's PMem, a CPU worker a socket, a 17.75 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`), the decode after 512 tokens, `experts_int8` | 38.1 positions/s | 7.79 tokens/s after 100k | 1,048,576 | v1.9.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 32 GB · MI50 | 188 GB + 1.5 TB PMem 100 (App Direct) | 2× Xeon Gold 6252 (48 cores) | PMem 100, a socket's each | the experts from each socket's PMem, a CPU worker a socket, a 17.75 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`), `experts_int8` | 31.4 positions/s | 7.56 tokens/s after 2k | 1,048,576 | v1.9.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 32 GB · MI50 | 188 GB | 2× Xeon Gold 6252 (48 cores) | NVMe RAID0 of two | the experts from the disk, a CPU worker (`sockets` 1), a 17.75 GB tier, the prompt streamed onto the card 4,096 rows a slice | 47.4 positions/s | 6.11 tokens/s after 20k | 1,048,576 | v1.9.4 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | the experts from the disk, every byte of RAM the cache, `experts_int8` | 14.3-14.5 positions/s | 4.7-5.0 tokens/s after 1k | — | v0.21.2 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 32 GB · MI50 | 384 GB (DDR4-2666) | 2× Xeon Gold 6252 (48 cores) | NVMe (the n-gram tables) | every expert in RAM, a CPU worker a socket, a 15.75 GB tier on the card, the prompt streamed onto the card 8,192 rows a slice, the n-gram tables from the disk (`sockets` 2 and `experts_from` `ram` named, the rest `auto`), the decode after a 2,000-token warm decode | 90.5 positions/s | 12.09 tokens/s after 20k | 1,048,576 | v4.0.0 |
<!-- /rates -->

### Two cards or more

A model's every layer split over the cards of one machine (`num_cards`), or its layers over machines in a ring
(`pipeline_parallelism`).

<!-- rates:machine multi -->
| Model | GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 4× 32 GB · MI50, 155 W | — | EPYC 7532 (32 cores) | — | every layer over 4 cards | 194 positions/s | 37.2 tokens/s after 2k | — | v0.11.0 |
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 2× 32 GB · MI50, 155 W | — | EPYC 7532 (32 cores) | — | every layer over 2 cards | 158 positions/s | 38.4 tokens/s after 2k | — | v0.11.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 2× 16 GB · MI50 | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every layer over 2 cards, the experts a share on each | 186.0-186.3 positions/s | 35.53-35.55 tokens/s after 2k | 1,048,576 | v1.8.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 2× 16 GB · MI50 | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every layer over 2 cards, the experts a share on each | 87.8 positions/s | 27.04 tokens/s after 100k | 1,048,576 | v1.8.0 |
| [Inkling 2 Mini](models.md#inkling-2-mini) `D8E4` | 2× 32 GB · MI50 | 188 GB | 2× Xeon Gold 6252 (48 cores) | — | every layer over 2 cards, the experts a share on each, the prompt streamed onto both 4,096 rows a slice (`auto`) | 170.0 positions/s | 33.46 tokens/s after 20k | 1,048,576 | v1.10.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 2× 16 GB · MI50 | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every layer over both cards, the experts in RAM, a 12.5 GB tier on each | 85.9 positions/s | 32.22 tokens/s after 100k | 262,144 | v0.24.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 2× 16 GB · MI50 | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every layer over both cards, the experts in RAM, a 12.5 GB tier on each | 251-256 positions/s | 46.0 tokens/s after 2k | 262,144 | v0.24.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 2× 16 GB · MI50 | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | every layer over both cards, the experts from the disk on both sockets, a 0.5 GB tier lent the cache's unreached rows, the prompt streamed onto the cards (`auto`) | 63.5 positions/s | 2.62 tokens/s after 20k | 753,664 | v1.9.1 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 2× 16 GB · MI50 | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | every layer over both cards, the experts from the disk on one socket, a 0.5 GB tier lent the cache's unreached rows, the prompt a chunk at a time (`stream` false) | 10.6 positions/s | 2.46 tokens/s after 20k | 882,688 | v1.9.1 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 2× 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every layer over both cards, every expert in RAM, a 14 GB tier on each, `experts_int8` | 54.6-56.4 positions/s | 11.2-11.3 tokens/s after 2k | 1,048,576 | v0.21.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 2× 32 GB · MI50 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | every layer over both cards, every expert in RAM, a 14 GB tier on each, `experts_int8` | 74.4 positions/s | 11.2 tokens/s after 100k | 1,048,576 | v0.22.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 2× 32 GB · MI50 | 384 GB (DDR4-2133) | 2× Xeon Gold 6252 (48 cores) | — | every layer over both cards, every expert in RAM, a 13 GB tier on each, the prompt streamed onto both 4,096 rows a slice (`auto`) | 183.8 positions/s | 15.77 tokens/s after 20k | 1,048,576 | v3.0.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 6× 32 GB · MI50 over two machines | — | 2× Xeon E5-2680 v4 (28 cores) and an EPYC | — | a ring of six, every expert on the cards, `experts_int8` | — | 20.1 tokens/s after short | 1,048,576 | v0.22.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 2× 32 GB · MI50 | 188 GB | 2× Xeon Gold 6252 (48 cores) | NVMe RAID0 of two | every layer over both cards (`cards`), the experts from the disk, a 21.25 GB tier on each, the prompt streamed onto both 4,096 rows a slice | 47.5 positions/s | 6.80 tokens/s after 20k | 1,048,576 | v1.10.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 2 × 32 GB · MI50 | 384 GB (DDR4-2133) | 2× Xeon Gold 6252 (48 cores) | NVMe (the n-gram tables) | every expert in RAM (253 GB), a 23 GB tier on each card, the n-gram tables from the disk | 32.65 positions/s | 12.55 tokens/s after 1k | 4,096 as run | v3.0.0 |
<!-- /rates -->

### An older card or an integrated GPU

Through OpenCL: 2.0 for a card without its vendor's own family, 1.2 for an older NVIDIA card (`nvidia_opencl1`) or an
older integrated GPU (`intel_opencl1_igpu`).

<!-- rates:machine opencl -->
| Model | GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|---|
| [Qwen 3.5 4B](models.md#qwen-35-4b) `D4` | 16 GB · RTX 5060 Ti, OpenCL 1.2 | 62 GB | Xeon W-2123 (4 cores) | — | on the card | 175.9 positions/s | 47.1 tokens/s after 8k | — | v0.22.0 |
| [MiniCPM5-15B-A2.5B](models.md#minicpm5-15b-a25b) `D8E4` | 4 GB · RTX 5060 Ti, OpenCL 1.2, 3.9 GB free | 8 GB | Xeon W-2123 (4 cores) | SATA SSD | the experts from the disk, no tier (`auto`), from a 20k checkpoint | 15.6 positions/s | 7.44 tokens/s after 20k | 100,352 | v3.0.0 |
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 16 GB · RTX 5060 Ti, OpenCL 1.2 | 62 GB | Xeon W-2123 (4 cores) | — | on the card | 15.1 positions/s | 14.4 tokens/s after 2k | — | v0.20.0 |
| [Qwen 3.8 27B](models.md#qwen-38-27b) `D4` | 32 GB · MI50, OpenCL 2.0 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | on the card | 52.5 positions/s | 10.4 tokens/s after 2k | — | v0.5.1 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · RTX 5060 Ti, OpenCL 1.2 | 62 GB | Xeon W-2123 (4 cores) | — | the experts in RAM, no tier | 37.1 positions/s | 23.0 tokens/s after 2k | — | v0.20.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 32 GB · MI50, OpenCL 2.0 | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | the experts in RAM, an 18 GB tier | 49-51 positions/s | 13.5 tokens/s after 2k | — | v0.20.0 |
<!-- /rates -->

## Several conversations at once

With `multi_user` "yes" a Qwen MoE model, Qwen 3.8 Flash-Next, GLM 5.3 Flash and DeepSeek-V4.1-Flash answer two
conversations at once — on
one card, the card on one conversation's layers while the CPU computes the other's experts, or one on each card — each
answering what it would answer alone, every expert in RAM ([`config.md`](config.md), `multi_user`). One on each card,
each card keeps a tier of its own for its conversation (DeepSeek's none yet). The two together, against one
conversation's tokens a second:

| Model | GPU | CPU | How | The two together | Version |
|---|---|---|---|---|---|
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 16 GB · MI50 | 2× Xeon E5-2680 v4 (28 cores) | two on one card | 1.65-1.77× — 32 tokens/s each through the server | v0.24.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 2× 16 GB · MI50 | 2× Xeon E5-2680 v4 (28 cores) | one on each card | 1.71× | v0.24.0 |
| [Qwen 3.5 122B-A10B](models.md#qwen-35-122b-a10b) `D8E4` | 16 GB · MI50 | 2× Xeon E5-2680 v4 (28 cores) | two on one card | 1.31× | v0.24.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 16 GB · MI50 | 2× Xeon E5-2680 v4 (28 cores) | two on one card | 1.57× — 27.9 tokens/s together against 17.7 | v0.24.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 2× 16 GB · MI50 | 2× Xeon E5-2680 v4 (28 cores) | one on each card, a 10 GB tier on each | 2.02× — 47.8 tokens/s together against 23.6 | v0.24.0 |
| [Qwen 3.8 Flash-Next](models.md#qwen-38-flash-next) `D8E4` | 4× 32 GB · MI50 | 2× Xeon E5-2680 v4 (28 cores) | one on each of four cards, each tier warmed on its conversation | 2.01× — 52.8 tokens/s together against 26.2 | v0.24.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 32 GB · MI50 | 2× Xeon Gold 6252 (48 cores) | two on one card | ~1.77× | v0.24.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 32 GB · MI50 | 2× Xeon Gold 6252 (48 cores) | two on one card, a CPU worker a socket | 1.53× — 21.0 tokens/s together against 13.7 | v0.25.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 2× 32 GB · MI50 | 2× Xeon Gold 6252 (48 cores) | one on each card | 1.63× — 23.0 tokens/s together against 14.1 | v0.26.0 |
| [DeepSeek-V4.1-Flash](models.md#deepseek-v41-flash) `D8E4` | 2× 32 GB · MI50 | 2× Xeon Gold 6252 (48 cores) | one on each card, a CPU worker a socket | 1.66× — 24.0 tokens/s together against 14.5 | v0.26.0 |
| [Qwen 3.6 35B-A3B](models.md#qwen-36-35b-a3b) `D8E4` | 2× 16 GB · MI50 | 2× Xeon E5-2680 v4 (28 cores) | one on each card, a 10.25 GB tier on each — the boot's setup at 262,144 positions, after a 2k prompt | 2.07-2.12× — 99.8-100.0 tokens/s together against 47.2-48.2; with no tier 62.2-62.9 against 33.5-34.1 | v0.26.0 |
| [GLM 5.3 Flash](models.md#glm-53-flash) `D8E4` | 2× 32 GB · MI50 | 2× Xeon Gold 6252 (48 cores) | one on each card, a 10.75 GB tier on each — the boot's setup at 1,048,576 positions, after a 2k prompt | 1.66× — 27.3 tokens/s together against 16.5; with no tier 23.2 against 13.2 | v0.26.0 |

Two at once gain as far as the card's part of a token takes as long as the CPU's: where a token is mostly the CPU's
experts — the 122B — they gain less. A card each gains most with its tier: every card computes its own conversation's
most picked experts and the CPU only the rest — the 35B 99.8 tokens/s together with a tier on each card against 62.9
without, GLM 27.3 against 23.2, from the same setup with `card_experts_gb` 0. A
config that reads the experts from the disk is refused with several conversations: RAM would be a cache of them that
each conversation keeps its own way.

## The machines

| | The R730 (the test server) | The Precision 5820 (a desktop) | A Ryzen desktop |
|---|---|---|---|
| Card | two AMD Instinct MI50 32 GB (1,024 GB/s) | an NVIDIA GeForce RTX 5060 Ti 16 GB (sm_120, 36 SMs, 448 GB/s) | an NVIDIA GeForce RTX 5070 Ti 16 GB on PCIe 4 x8 |
| CPU | two Xeon E5-2680 v4 (28 cores, AVX2) | a Xeon W-2123 (Skylake, four cores, AVX-512) | a Ryzen 7 5800X (AVX2) |
| RAM | 256 GB, 126 GB/s | 62 GB of DDR4-2400 in two channels | 32 GB |
| Disk | six NVMe drives in one array, ~9 GB/s cool and 6.6 GB/s hot (older rows: one drive, 5 or 2.6 GB/s) | NVMe, 5 GB/s; four drives in one array since 2026-10-28 | — |

Tensor parallelism was measured on a fourth: an EPYC 7532 with four MI50 32 GB on PCIe 4, each held to 155 W.

**How it is measured.** `test/src_runtime_bench.py`: a prompt of the length the decode column names (`2k` about 2,000
positions; the lineup's rows 100,000 where the setup's context holds them), then 32-128 tokens; with the experts on the
CPU about 1,000 positions, then 128 tokens (32 in GLM's earliest rows). Each token is
the most likely one, and the answer's rate is measured after the prompt, from its 10th token on. "All in RAM" means
every expert is already in memory; the other rows start cold, under the memory limit shown, with the expert files
dropped from the operating system's cache first. A rate in brackets is on a short prompt, from the check against
Hugging Face's answer. A row of an older version has not been measured again since; the rows of v0.3 were measured with
its card kernels, and where a card does part of the work they are a floor.

**Through the server**, which the chat's meter shows, each token is drawn with the model's sampler — its repetition
penalty, temperature, top k and top p — on the card, and the draw costs a token next to nothing: the server answers at
the rates below. Up to v0.11.0 that held on AMD cards through ROCm alone. Elsewhere the draw's top k ran nn's
generic body, which reads the whole vocabulary once for each of the `k` picks, and on one CPU lane also asks every value
whether an earlier pick took it. Every family now has its own top k but the OpenCL 1.2 one, the same picks and
weights to the bit (v0.11.1):

| Qwen 3.6 35B-A3B (248,320 logits, a top 20) | a draw's top k, before → after | the answer drawn as the server draws it, before → after |
|---|---|---|
| the RTX 5060 Ti, its experts in RAM and an 11.25 GB tier | 13.8 ms → 0.024 ms | 32.4-35.0 → 58.4-68.0 tokens/s (Ministral 3 14B `D4`: 35.0-36.9 → 46.1-48.5) |
| one MI50 through OpenCL | 50.2 ms → 0.89 ms | 11.9 → 29.9 tokens/s on a short prompt |
| the CPU alone, the R730 (`D8E4`) | 22.0 ms → 0.034 ms | 11.4 → 16.6 tokens/s on a short prompt |
| the CPU alone, the RTX 5060 Ti's desktop (`D8E4`) | → 0.031 ms | 8.4-8.7 → 10.2-10.9 tokens/s in the chat |
| one MI50 through ROCm | its own already | 99.7 tokens/s drawn, 100.5 greedy, on a short prompt |

## In the chat

**In the chat.** The server as it starts with the model's own config — its sampler, the setup it chooses for the
machine — and the answer's rate as the chat's meter reads it: a new conversation, a story of 512 tokens (256 for the
122B, GLM and the CPU alone), from its second token on; three answers a boot, two boots (one for the 122B and GLM), the
process held to the RAM a row names with no swap, a smaller card's room the rest of the card held. Its conversations are
short — from 54 positions, Ministral's from 583 (its own system prompt) — so it answers faster than the rows after a
prompt below.

| Model | The machine | The setup the server chooses | In the chat |
|---|---|---|---|
| Ministral 3 14B `D4` | the card, 62 GB of RAM | on the card | 44.8 tokens/s |
| Ministral 3 14B `D8` | the same | on the card | 27.7 tokens/s |
| Qwen 3.8 27B `D4` | the same | on the card, a 35,840-token context | 24.5 tokens/s |
| Qwen 3.6 35B-A3B `D8E4` | the same | the dense part on the card, the experts on the CPU in RAM, an 11.75 GB tier | 72.0 tokens/s (62 the first answer after a boot; v0.21.0) |
| Qwen 3.6 35B-A3B `D8E4` | the same, a config with `"card_experts": "no"` | the experts on the CPU in RAM, no tier | 30.4 tokens/s |
| Qwen 3.6 35B-A3B `D8E4` | the same, a config with `"card": "cpu"` | the CPU alone | 9.2 tokens/s |
| Qwen 3.5 122B-A10B `D8E4` | the same | the experts on the CPU, read from the disk | 9.7 tokens/s (v0.19.0) |
| Qwen 3.5 122B-A10B `D8E4` | the same, a config with `"experts_from": "ram"`, held to 61 GB | the experts on the CPU in RAM (54 GB), a 5 GB tier lent 2.9 GB of the cache's rows (7.75 GB at a context of 32,768: 17.2 with v0.19.0) | 17.5 tokens/s (v0.21.0) |
| GLM 5.3 Flash `D8E4` | the same | the experts on the CPU, read from the disk | 3.3 tokens/s |
| Qwen 3.6 35B-A3B `D8E4` | the card, 28 GB of RAM | as with 62 GB | 71.7 tokens/s (62-63 the first; v0.21.0) |
| Qwen 3.6 35B-A3B `D8E4` | 11.6 GB of the card free — a 12 GB card's room — 62 GB of RAM | the experts in RAM, a 7.5 GB tier | 69.9 tokens/s (62 the first; v0.21.0) |
| Qwen 3.6 35B-A3B `D8E4` | 7.8 GB of the card free — an 8 GB card's room — 32 GB of RAM | the experts in RAM, a 4 GB tier | 62.3 tokens/s (58 the first; v0.21.0) |
| Ministral 3 14B `D4` | the same | on the card, a 4,096-token context | 44.9 tokens/s |
| Qwen 3.5 122B-A10B `D8E4` | 7.5 GB of the card free, 32 GB of RAM | the experts on the CPU, read from the disk, a context of 33,792 | 8.3 tokens/s (v0.19.0) |
| Qwen 3.5 122B-A10B `D8E4` | the card, 28 / 32 GB of RAM | the same | 7.8 / 8.3 tokens/s (v0.19.0) |
| GLM 5.3 Flash `D8E4` | the card, 28 / 32 / 60 GB of RAM | the experts on the CPU, read from the disk | 2.4 / 2.5 / 3.25 tokens/s |

## How good each pack is: perplexity

The same text through every pack: the first 16 windows of 512 tokens of WikiText-2's test split, each read from a fresh
conversation, every next token scored from the model's own logits. **Perplexity** compares packs of one model, or of
models sharing a tokenizer (the Qwen ones); **bits per byte** — the same score over the text's bytes instead of its
tokens — compares any two models. Lower is better in both. The original weights' score (bf16, through Hugging Face's own
implementation) is given where the checkpoint fits the R730's memory.

| model | pack | weights | perplexity | bits per byte | against the original |
|---|---|---|---|---|---|
| GLM 5.3 Flash | D8E4 | 154 GiB | 3.018 | 0.3584 | |
| GLM 5.3 Flash | D4E4 (published) | 151 GiB | 3.095 | 0.3666 | |
| Qwen 3.5 397B-A17B | D4E4 (published) | 193 GiB | 3.548 | 0.4167 | |
| Qwen 3.5 122B-A10B | D8E4 (published) | 63 GiB | 5.926 | 0.5855 | |
| Qwen 3.5 122B-A10B | D4E4 (published) | 61 GiB | 7.017 | 0.6411 | |
| Qwen 3.6 35B-A3B | original (bf16) | 67 GiB | 8.886 | 0.7188 | — |
| Qwen 3.6 35B-A3B | D8E8 | 34 GiB | 8.887 | 0.7189 | +0.01% |
| Qwen 3.6 35B-A3B | D8E5 | 23 GiB | 8.900 | 0.7193 | +0.15% |
| Qwen 3.6 35B-A3B | D8E4 (published) | 18 GiB | 8.958 | 0.7215 | +0.8% |
| Qwen 3.6 35B-A3B | D4E4 (published) | 18 GiB | 9.430 | 0.7384 | +6.1% |
| Qwen 3.8 27B | D8 | 26 GiB | 9.053 | 0.7250 | |
| Qwen 3.8 27B | D4 (published) | 15 GiB | 9.259 | 0.7324 | |
| Ministral 3 14B | original (bf16) | 25 GiB | 9.807 | 0.7623 | — |
| Ministral 3 14B | D8 (published) | 12.6 GiB | 9.814 | 0.7626 | +0.07% |
| Ministral 3 14B | D4 (published) | 6.9 GiB | 10.275 | 0.7779 | +4.8% |

The dense part's precision is what costs: 8 bits there instead of 4 gains the 35B 6%, the 122B 18%, GLM 2.5%, the 27B
(all dense) 2.2% — while the experts past 4 bits gain under 1% (▶ `compression.md` for why). Between models the order is
the one their sizes suggest, but read it as how well each predicts encyclopedia text, which rewards having seen and
kept more of it; it does not measure reasoning, code or following instructions. The 35B with its experts on the CPU
scores 8.962 exact and 8.963 with `experts_int8`.

## What limits the experts on the disk: the drive

With the experts on the CPU, each is kept in the engine's own memory once it has been used, and one that is not is read
from its file straight into memory (`O_DIRECT`) while the others compute. A miss then costs what its bytes cost to read.
One GLM 5.3 Flash MoE layer on one socket, one of its 8 picks not in memory, measured on the test machine's single
PCIe 3 drive:

```
scale: 20 characters = 1 ms          0 ms                1.0                 2.0       2.5
                                     |-------------------|-------------------|---------|
the 7 experts in memory              [============================]                        1.4 ms of compute
the missing one, read (6.3 MB)       [===============================================]     2.4 ms — PCIe 3 x4 NVMe, 2.6 GB/s
  then computed                                                                    [====]  0.2 ms
                                                          ^ the layer waits ~1 ms for the disk

the same read, a drive twice as fast [========================]                            ~1.2 ms — a PCIe 4 NVMe:
  then computed                                               [====]                       nothing waited for
```

Where most of a token's experts are in memory — GLM with 128 GB — a fast disk removes most of the wait: from the
5 GB/s disk GLM answers 5.7 tokens a second, 85% of its rate with every expert in RAM (6.7). Where
many come from the disk — GLM with 64 GB, ~800 MB of reads a token — the rate follows the drive's almost directly.
The 35B on the CPU alone with 12 GB of RAM reads about 24 MB a token, under 1 GB/s at its peak, so any NVMe drive that
sustains 2.5 GB/s serves it with room to spare.

**NVMe drives slow down when they are hot.** The 5 GB/s disk keeps its rate for about 30 seconds of reading without
a pause; past 75 °C it throttles and holds a steady 2.4 GB/s, less than the 2.6 GB/s disk. A sustained read is what
GLM with 64 GB does for its whole answer: its rows with a 5 GB/s disk from before v0.3 slowed so. Give an NVMe drive air on the side that carries its controller.

Projected from the R730's rows: with the disk holding 5 GB/s, GLM with 64 GB should answer about **2.5 tokens a
second**. A token there is ~270 ms of computing plus its wait on reads, and the wait scales with the bytes read over
the drive's rate — fitted on two 64 GB runs from before v0.3 (2.6 GB/s 1.9 tokens/s, 5 GB/s 1.55), and checked against the 128 GB row ([GLM 5.3 Flash](models.md#glm-53-flash)), which it reproduces. Past
about 5 GB/s the computing dominates: 6 GB/s gives ~2.65, and a disk that took no time at all ~3.7. Measured since on
the RTX 5060 Ti's desktop ([a 16 GB card](#a-16-gb-card)): with 60 GB and a 5 GB/s disk GLM answers at **3.0 tokens a second**, and holding
that disk to 2.5 GB/s costs it 16% — past 5 GB/s the computing dominates there too.

## How much memory a model needs

How much memory a model needs for few misses depends on its router. Counted over 600 tokens of one prompt, 90% of a
layer's picks go to 29% of the 35B's experts, 36% of the 122B's and 41% of GLM's — and each model's cache, holding
about that share, answers close to 90% of its reads from memory: the 35B with 8 GB (about a third of its experts) 90%,
the 122B with 32 GB (about half) 87%, GLM with 64 GB (about 40%) 77-80%. GLM's busiest experts are as concentrated as
the Qwens'; its tail is longer, so it needs a larger share held for the same rate.
