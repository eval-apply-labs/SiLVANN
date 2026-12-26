# Models

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/models_dark.svg">
  <img src="images/models_light.svg" alt="What each model needs: every pack's download on a doubling scale of
  gigabytes, from Qwen 3.5 2B's 1.7 GB to DeepSeek-V4.1-Flash-1017's 492 GB, set against the card and the RAM this page
  says it needs. Qwen 3.5 2B is for a phone, 2.5 GB at the load's peak; Qwen 3.5 4B's D4 for the CPU alone and small
  cards; Ministral 3 14B's D4 for 8 GB cards and its D8 for 16 GB cards; Qwen 3.5 122B-A10B for 8 GB cards, its
  experts 54 GB; Qwen 3.8 Flash-Next a 16 GB card, 32 GB of RAM and a fast NVMe drive, its experts 57 GB, 48 GB of the
  download read from the disk; GLM 5.3 Flash on the CPU alone, 30 GB of RAM its least; DeepSeek-V4.1-Flash-1017's
  experts 272 GB, 203 GB of the download read from the disk. Qwen 3.5 4B's D8, Qwen 3.8 27B, Qwen 3.6 35B-A3B and
  Qwen-Image 2.1 are drawn by their download alone: their sections, and users.md for the picture model, say more.">
</picture>

Every model this release runs, every pack of each, and every machine each was measured on: a model's table in the
columns [`results.md`](results.md)'s are in, its card linking that kind of machine there. Which model suits a machine:
[`results.md`](results.md#which-model-for-your-machine).

## The packs

| Model | Pack | Weights | Download |
|---|---|---|---|
| Qwen 3.5 2B (dense, text only) | `D4`, for a phone ([`android.md`](android.md)) | 1.7 GB — 4 bits | [eval-apply/silvann_tq_D4_qwen3.5_2b](https://huggingface.co/eval-apply/silvann_tq_D4_qwen3.5_2b) |
| Qwen 3.5 4B (dense) | `D4`, for the CPU alone and small cards | 3.5 GB — 4 bits | [eval-apply/silvann_tq_D4_qwen3.5_4b](https://huggingface.co/eval-apply/silvann_tq_D4_qwen3.5_4b) |
| Qwen 3.5 4B | `D8` | 5.3 GB — 8 bits | [eval-apply/silvann_tq_D8_qwen3.5_4b](https://huggingface.co/eval-apply/silvann_tq_D8_qwen3.5_4b) |
| MiniCPM5-15B-A2.5B (OpenBMB; mixture of experts, 2.5B active) | `D8E4`, for small cards and little RAM | 8.3 GB — experts 4 bits, the rest 8 | [eval-apply/silvann_tq_D8E4_minicpm5_15b_a2.5b](https://huggingface.co/eval-apply/silvann_tq_D8E4_minicpm5_15b_a2.5b) |
| Ministral 3 14B (dense, Mistral AI) | `D4`, for 8 GB cards | 7.4 GB — 4 bits | [eval-apply/silvann_tq_D4_ministral_3_14b](https://huggingface.co/eval-apply/silvann_tq_D4_ministral_3_14b) |
| Ministral 3 14B | `D8`, for 16 GB cards | 13.5 GB — 8 bits | [eval-apply/silvann_tq_D8_ministral_3_14b](https://huggingface.co/eval-apply/silvann_tq_D8_ministral_3_14b) |
| Inkling 2 Mini (Thinking Machines; mixture of experts, 5.4B active of 26.4B) | `D8E4` | 14 GB — experts 4 bits, the rest 8 | [eval-apply/silvann_tq_D8E4_inkling2_mini](https://huggingface.co/eval-apply/silvann_tq_D8E4_inkling2_mini) |
| Qwen 3.8 27B (dense) | `D4` | 15 GB — 4 bits | [eval-apply/silvann_tq_D4_qwen3.8_27b](https://huggingface.co/eval-apply/silvann_tq_D4_qwen3.8_27b) |
| Qwen 3.6 35B-A3B (mixture of experts, 3B active) | `D8E4` | 19 GB — experts 4 bits, the rest 8 | [eval-apply/silvann_tq_D8E4_qwen3.6_35b_a3b](https://huggingface.co/eval-apply/silvann_tq_D8E4_qwen3.6_35b_a3b) |
| Qwen 4 35B-A3B (mixture of experts, 3B active; an n-gram memory) | `D8E4` | 38 GB — experts 4 bits, the rest 8; 19 GB of it the n-gram memory's table | [eval-apply/silvann_tq_D8E4_qwen4_35b_a3b](https://huggingface.co/eval-apply/silvann_tq_D8E4_qwen4_35b_a3b) |
| Qwen 3.5 122B-A10B (mixture of experts, 10B active) | `D8E4`, for 8 GB cards | 67 GB — experts 4 bits, the rest 8 | [eval-apply/silvann_tq_D8E4_qwen3.5_122b_a10b](https://huggingface.co/eval-apply/silvann_tq_D8E4_qwen3.5_122b_a10b) |
| Qwen 3.8 Flash-Next (512 experts, 10 active; an n-gram memory) | `D8E4` | 111 GB — experts 4 bits, the rest 8; 48 GB of it the n-gram memory's table, read from the disk | [eval-apply/silvann_tq_D8E4_qwen3.8_flash_next](https://huggingface.co/eval-apply/silvann_tq_D8E4_qwen3.8_flash_next) |
| GLM 5.3 Flash | `D8E4` | 166 GB — experts 4 bits, the rest 8 | [eval-apply/silvann_tq_D8E4_glm_5.3_flash](https://huggingface.co/eval-apply/silvann_tq_D8E4_glm_5.3_flash) |
| ERNIE 5.5 Flash Preview (Baidu; mixture of experts, 512 experts, 10 active) | `D8E4` | 155 GB — experts 4 bits, the rest 8 | [eval-apply/silvann_tq_D8E4_ernie_5.5_flash_preview](https://huggingface.co/eval-apply/silvann_tq_D8E4_ernie_5.5_flash_preview) |
| DeepSeek-V4.1-Flash-1214 (384 experts, 6 active; text and pictures; December's update of -1017, the same architecture) | `D8E4` | 492 GB — experts 4 bits, the rest 8; 203 GB of it the n-gram memory's tables, read from the disk | [eval-apply/silvann_tq_D8E4_deepseek_v4.1_flash_1214](https://huggingface.co/eval-apply/silvann_tq_D8E4_deepseek_v4.1_flash_1214) |
| DeepSeek-V4.1-Flash-1017 (the October release; its pack stays, `silvann list` offers -1214) | `D8E4` | 492 GB — experts 4 bits, the rest 8; 203 GB of it the n-gram memory's tables, read from the disk | [eval-apply/silvann_tq_D8E4_deepseek_v4.1_flash_1017](https://huggingface.co/eval-apply/silvann_tq_D8E4_deepseek_v4.1_flash_1017) |
| Qwen-Image 2.1 (pictures from a prompt: a 7B diffusion transformer, Qwen3-VL 8B's text model as its encoder) | `D8` | 18 GB — the transformer and the encoder 8 bits, the picture decoder 16 | [eval-apply/silvann_tq_D8_qwen_image_2.1](https://huggingface.co/eval-apply/silvann_tq_D8_qwen_image_2.1) |

Qwen 3.5 397B-A17B runs too, but its pack is not published: GLM 5.3 Flash and DeepSeek-V4.1-Flash do more at its size.
The `D4E4` packs of the 35B, the 122B and GLM were retired in v0.18.0 — their `D8E4` hold the same 4-bit experts. A
pack keeps each routed expert as a record of its own, one read from the disk
([`users.md`](users.md#5-the-experts-on-the-disk)); a pack downloaded before v0.18.1 is not supported:
download it again.

The name says the bits: `D8E4` is the dense matrices at 8 and the experts at 4; `D4` a dense model at 4. The 8-bit dense
part is the one that pays — ▶ [`compression.md`](compression.md), and how close each pack comes to the original weights
is in [`results.md`](results.md#how-good-each-pack-is-perplexity). `silvann list` (`python3 silvann_core.py list-models`)
lists the packs on offer and any other that is here — every pack is on [Hugging Face](https://huggingface.co/eval-apply) —
and `download-model NAME` fetches one into `models/` — a pack the list does not offer too, as GLM 5.3 Flash's
(`download-model silvann_tq_D8E4_glm_5.3_flash`), and any other by its repository (`owner/name`).

Each model keeps its own licence, which is in its folder once downloaded: Qwen's, Mistral's, OpenBMB's and Baidu's
Apache-2.0, GLM's and DeepSeek's MIT — but Qwen 3.8 Flash-Next's, the Qwen Community License 1.0.
⚠ Qwen 3.8 Flash-Next's licence asks for a separate licence from Qwen before a Model-as-a-Service or AI work-assistant
business uses it commercially (its own internal use excepted), and for its name to be shown in a product past
100,000,000 monthly users or US$20,000,000 monthly revenue: read its `LICENSE` before serving it to others.
⚠ Qwen-Image 2.1's is the Qwen Research License Agreement: research and other non-commercial use only. A picture model
runs as a server's model of its own: [`users.md`](users.md#a-picture-model-qwen-image-21).

## Qwen 3.5 2B

The 4B's family at half its size: 24 layers, hidden 2,048, the same vocabulary and its head the embedding. Its pack is
text only — the vision tower and the multi-token prediction layer left out — so that it loads within what a phone leaves
free: about 1.9 GB held once loaded, 2.5 GB at the load's peak.

<!-- rates:model Qwen 3.5 2B -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [none](results.md#a-phone) | 5.4 GB | Snapdragon G3x Gen 1 (8 Arm cores) | — | `D4` · Android (Termux), `SILVANN_ARM_INT8=1` | 15.2-15.9 positions/s | 8.02-9.60 tokens/s after 163 | — | main |
| [none](results.md#a-phone) | 5.4 GB | Snapdragon G3x Gen 1 (8 Arm cores) | — | `D4` · Android (Termux), exact | 14.7-18.0 positions/s | 4.21-5.36 tokens/s after 163 | — | main |
| [none](results.md#no-graphics-card) | 125 GB | Xeon E5-2680 v4, 4 threads | — | `D4` · the CPU alone | 26.4 positions/s | 7.55-7.64 tokens/s after 163 | — | main |
<!-- /rates -->

It answers Hugging Face's greedy continuation token for token, its top five logits 0.36 off on average on the phone, the
same through its int8 arithmetic (`measurements/2026-11-10_nn171_razer_edge.md`). On the phone, `SILVANN_ARM_INT8=1`
multiplies its weights in integers (`sdot`): 1.7× the exact route's rate there.

## Qwen 3.5 4B

A dense model of Qwen 3.5's family — the 27B's, smaller: 32 layers, three Gated DeltaNet layers to one of attention, its
embedding and its head one matrix. For a machine without a card, or a small one: its `D4` answers on four cores of a
2016 server Xeon at 4 tokens a second.

<!-- rates:model Qwen 3.5 4B -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8` · on the card | 964 positions/s | 75.8 tokens/s after 2k | — | v0.22.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D4` · on the card | 979 positions/s | 101.9 tokens/s after 2k | — | v0.22.0 |
| [none](results.md#no-graphics-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8` · the CPU alone | 51.4 positions/s | 11.7 tokens/s after 550 | — | v0.22.0 |
| [none](results.md#no-graphics-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D4` · the CPU alone | 18.9 positions/s | 7.95 tokens/s after 8k | 8,320 | v0.22.0 |
| [none](results.md#no-graphics-card) | 8 GB | Xeon W-2123 (4 cores) | — | `D8` · the CPU alone | 10.4 positions/s | 3.46 tokens/s after 32k | 32,768 | v1.8.1 |
| [none](results.md#no-graphics-card) | 8 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8` · the CPU alone | 25.1 positions/s | 5.89 tokens/s after 32k | 32,768 | v1.8.1 |
| [none](results.md#no-graphics-card) | 8 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8` · the CPU alone | 51.5 positions/s | 10.52 tokens/s after 2k | 32,768 | v1.8.1 |
| [none](results.md#no-graphics-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D4` · the CPU alone | 55.3 positions/s | 17.8 tokens/s after 550 | — | v0.22.0 |
| [none](results.md#no-graphics-card) | 251 GB | Xeon E5-2680 v4, 4 threads | — | `D8` · the CPU alone | 9.8 positions/s | 2.3 tokens/s after 550 | — | v0.22.0 |
| [none](results.md#no-graphics-card) | 251 GB | Xeon E5-2680 v4, 4 threads | — | `D4` · the CPU alone | 10.1 positions/s | 4.0 tokens/s after 550 | — | v0.22.0 |
| [16 GB · RTX 5060 Ti, OpenCL 1.2](results.md#an-older-card-or-an-integrated-gpu) | 62 GB | Xeon W-2123 (4 cores) | — | `D4` · on the card | 175.9 positions/s | 47.1 tokens/s after 8k | — | v0.22.0 |
<!-- /rates -->

Both packs answer Hugging Face's greedy continuation token for token, the `D4` its logits 0.33 off on average and the
`D8` 0.05 (`measurements/2026-10-28_qwen35_4b_node03.md`). Four of the R730's threads stand in for a small machine's CPU;
a recent four-core one is likely faster.

## Ministral 3 14B

<!-- rates:model Ministral 3 14B -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [8 GB · RTX 5060 Ti, 7.8 GB free](results.md#an-8-gb-card) | 32 GB | Xeon W-2123 (4 cores) | — | `D4` · on the card | 948 positions/s | 40.4 tokens/s after 2.6k | 4,096 | v0.20.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D4` · on the card | 952 positions/s | 40.4 tokens/s after 2.6k | — | v0.20.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8` · on the card | 868 positions/s | 25.9 tokens/s after 2.6k | 8,192 | v0.20.0 |
| [16 GB · RTX 5070 Ti](results.md#a-16-gb-card) | 32 GB | Ryzen 7 5800X (8 cores) | — | `D4` · on the card | 1,682 positions/s | 59.0 tokens/s after 2.6k | — | v0.11.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D4` · on the card | 162 positions/s | 42 tokens/s after 2.6k | — | v0.7.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8` · on the card | 158 positions/s | 30.6 tokens/s after 2.6k | — | v0.7.0 |
<!-- /rates -->

Ministral reads its prompt as rows, through nn's attention over many rows (v0.4.0, a position at a time, read 53
positions a second on the `D4` pack). Its chat template adds about 560 positions, so its rows read about 2,600, and a
short prompt about 620. On an 8 GB card at 4,096 positions it holds 7.7 GB of the 7.83 a headless card leaves, so on an
8 GB card that also drives a display it does not start. The RTX 5070 Ti has twice the 5060 Ti's memory bandwidth (896
GB/s against 448, by NVIDIA's figures), and Ministral answers 1.5 times as fast there; natively on Windows (v0.12.0, CUDA
13.4, the chat's meter) it answered at 58 tokens a second on a PC with the same card, processor and RAM. In the chat
([`results.md`](results.md#in-the-chat)) `D4` answers at 44.8 tokens a second and `D8` at 27.7 on the RTX 5060 Ti.

## MiniCPM5-15B-A2.5B

<!-- rates:model MiniCPM5-15B-A2.5B -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [none](results.md#no-graphics-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the CPU alone, the experts in RAM, from a 20k checkpoint | 4.5 positions/s | 3.10 tokens/s after 20k | — | v3.0.0 |
| [4 GB · RTX 5060 Ti, 3.9 GB free](results.md#a-4-gb-card) | 8 GB | Xeon W-2123 (4 cores) | SATA SSD | `D8E4` · the experts from the disk, no tier (`auto`), from a 20k checkpoint | 29.8 positions/s | 9.54 tokens/s after 20k | 100,352 | v2.0.0 |
| [4 GB · RTX 5060 Ti, OpenCL 1.2, 3.9 GB free](results.md#an-older-card-or-an-integrated-gpu) | 8 GB | Xeon W-2123 (4 cores) | SATA SSD | `D8E4` · the experts from the disk, no tier (`auto`), from a 20k checkpoint | 15.6 positions/s | 7.44 tokens/s after 20k | 100,352 | v3.0.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · every expert on the card (`experts_from` `card`) | 431.9 positions/s | 72.05 tokens/s after 20k | 442,368 | v2.0.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, no tier (`auto` at the model's whole length) | 45.1 positions/s | 22.86 tokens/s after 20k | 524,288 | v2.0.0 |
<!-- /rates -->

MiniCPM5 is for a small card and little RAM: 8.3 GB at `D8E4`, its routed experts 7 GB. Each token picks sixteen of them
beside a shared expert with no gate. On a card that holds them they all go there (`experts_from` `card`) — on a 16 GB card
beside a context of 442,368 positions, three times the tokens a second of the experts in RAM and ten times the prompt's
rate; `auto` at the model's whole length keeps them in RAM instead. On a smaller card the experts are in RAM or read from
the disk, and the card holds the rest of the model and the context: with a 4 GB card and 8 GB of RAM the boot reads them
from the disk, keeping the ones used in memory. No tier of them goes on the card beside the CPU's. The rows above are
measured after a 20,000-position prompt; the CPU's and the 4 GB card's from the state of one read on the 16 GB card, written
back into the setup, which then reads 2,000 positions more.

## Qwen 3.8 27B

<!-- rates:model Qwen 3.8 27B -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 16 GB | Xeon W-2123 (4 cores) | — | `D4` · on the card, the context the card holds | 221.3 positions/s | 14.32 tokens/s after 35k | 35,840 | v0.22.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | — | `D4` · on the card | 552-553 positions/s | 23.8-23.9 tokens/s after 2k | 35,840 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D4` · on the card | 486 positions/s | 22.2 tokens/s after 6k | 35,840 | v0.20.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D4` · on the card | 206 positions/s | 31.8 tokens/s after 2k | — | v0.20.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D4` · on the card | 69.1 positions/s | 21.3 tokens/s after 32k | — | v0.21.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D4` · on the card | 34.7 positions/s | 13.4 tokens/s after 100k | — | v0.21.0 |
| [4× 32 GB · MI50, 155 W](results.md#two-cards-or-more) | — | EPYC 7532 (32 cores) | — | `D4` · every layer over 4 cards | 194 positions/s | 37.2 tokens/s after 2k | — | v0.11.0 |
| [2× 32 GB · MI50, 155 W](results.md#two-cards-or-more) | — | EPYC 7532 (32 cores) | — | `D4` · every layer over 2 cards | 158 positions/s | 38.4 tokens/s after 2k | — | v0.11.0 |
| [16 GB · RTX 5060 Ti, OpenCL 1.2](results.md#an-older-card-or-an-integrated-gpu) | 62 GB | Xeon W-2123 (4 cores) | — | `D4` · on the card | 15.1 positions/s | 14.4 tokens/s after 2k | — | v0.20.0 |
| [32 GB · MI50, OpenCL 2.0](results.md#an-older-card-or-an-integrated-gpu) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D4` · on the card | 52.5 positions/s | 10.4 tokens/s after 2k | — | v0.5.1 |
<!-- /rates -->

Against one MI50 the 27B reads a prompt 2.7 times as fast on the RTX 5060 Ti (562 positions a second against 206) — the
card's tensor cores run the prompt's matrix products — and answers more slowly (24.0 tokens a second against 31.8): a
token reads every weight once, so the answer follows the memory's speed, 448 GB/s there against the MI50's 1,024. v0.19.0's
prompt GEMM on an MI50 stages a tile's slice once and four elements a load: the 27B reads a 2,000-position prompt at 199
positions a second where v0.18.1 read 107, and v0.20.0's tiled grouped scores 206 — the same words
(`measurements/2026-10-24_nn114_tile_staging_node03.md`). Past 32,000 positions its cache beyond the window is kept at 8
bits; v0.21.0's TurboQuant passes over it in slices (32,098 positions: 69.1 · 21.3 against v0.20.0's 25.3 · 9.95;
`measurements/2026-10-27_v0210_mi50_rows_node03.md`). Over two or four MI50s of one machine its layers split
(`"tensor_parallel"`, v0.11.0): a prompt 1.8 and 2.2 times as fast as one card's 88. Through OpenCL 1.2 a card reads a
prompt a position at a time; through CUDA the same card answers 1.3 to 2.6 times as fast. Three machines in a pipeline
(v0.3) answered at 6.8 tokens a second, the same tokens. In the chat on the RTX 5060 Ti: 24.5 tokens a second, a
35,840-token context.

## Inkling 2 Mini

<!-- rates:model Inkling 2 Mini -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [8 GB · RTX 5060 Ti, 7.8 GB free](results.md#an-8-gb-card) | 16 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (3.9 GB), 4,096 rows a slice (`auto`) | 281.0 positions/s | 17.01 tokens/s after 100k | 260,096 | v3.0.0 |
| [8 GB · RTX 5060 Ti, 7.8 GB free](results.md#an-8-gb-card) | 16 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows, 4,096 rows a slice (`auto`) | 320.5 positions/s | 22.41 tokens/s after 20k | 258,048 | v4.0.1 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 16 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (11.3 GB), 4,096 rows a slice (`auto`) | 325.5 positions/s | 32.68 tokens/s after 100k | 742,400 | v3.0.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 16 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (11.3 GB), 4,096 rows a slice (`auto`) | 244.6 positions/s | 29.27 tokens/s after 100k | 742,400 | v4.0.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (12.7 GB) | 150.8-151.7 positions/s | 36.65-36.99 tokens/s after 2k | 833,536 | v1.8.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (12.7 GB) | 101.6 positions/s | 31.92 tokens/s after 20k | 833,536 | v1.8.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (12.7 GB) | 64.6 positions/s | 24.05 tokens/s after 100k | 833,536 | v1.8.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (11.7 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 281.2 positions/s | 29.41 tokens/s after 2k | 772,096 | v4.0.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (11.7 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 255.3 positions/s | 27.37 tokens/s after 20k | 772,096 | v4.0.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (11.7 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 120.5 positions/s | 22.02 tokens/s after 100k | 772,096 | v4.0.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · on the card | 168.3-168.6 positions/s | 39.87-40.71 tokens/s after 2k | 119,808 | v1.8.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · on the card | 106.3-106.4 positions/s | 33.87-34.04 tokens/s after 20k | — | v1.8.0 |
| [2× 16 GB · MI50](results.md#two-cards-or-more) | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every layer over 2 cards, the experts a share on each | 186.0-186.3 positions/s | 35.53-35.55 tokens/s after 2k | 1,048,576 | v1.8.0 |
| [2× 16 GB · MI50](results.md#two-cards-or-more) | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every layer over 2 cards, the experts a share on each | 87.8 positions/s | 27.04 tokens/s after 100k | 1,048,576 | v1.8.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 188 GB | 2× Xeon Gold 6252 (48 cores) | — | `D8E4` · on the card | 110.6 positions/s | 35.66 tokens/s after 20k | 1,048,576 | v1.9.4 |
| [2× 32 GB · MI50](results.md#two-cards-or-more) | 188 GB | 2× Xeon Gold 6252 (48 cores) | — | `D8E4` · every layer over 2 cards, the experts a share on each, the prompt streamed onto both 4,096 rows a slice (`auto`) | 170.0 positions/s | 33.46 tokens/s after 20k | 1,048,576 | v1.10.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 16 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a tier lent the cache's unreached rows (11.3 GB), 4,096 rows a slice (`auto`) | 359.6 positions/s | 38.46 tokens/s after 20k | 742,400 | v4.0.0 |
<!-- /rates -->

Thinking Machines' mixture of experts: 26.4 B parameters, 5.4 B a token, 128 experts of which a position takes 8; 24
layers, the middle twelve run three times — 48 applications a position. Four of the 24 attend the whole context and the
rest a window of 1,024, and the four keep their keys and values in 8 bits but for the first and the latest positions
(`kv`, [its options](config.md#inkling-2-minis-options)), 16.6 KB a position against 32.3 in halves — so a long context
costs little: on a 16 GB MI50 the whole model holds 119,808 positions (95,232 on an RTX 5060 Ti), and with its experts
in RAM the card holds 833,536 (802,816), its tier lent the cache's rows a conversation has not reached. Over two 16 GB MI50s (`"num_cards": 2`, or
`"auto"`) every layer splits between them, the experts half on each, and the whole model holds its whole length,
1,048,576 positions ([tensor parallelism](config.md#tensor-parallelism)); after 100,000 positions the two cards read a
prompt at 88 positions a second and answer at 27.0 tokens a second, where one card with its experts in RAM reads at 65
and answers at 24.1.
Checked against Hugging Face's own model: over 1,601 positions its next token was Hugging Face's at 95.8 % of them. Its
prompt is read as rows, 256 positions at a time.

## Qwen 3.6 35B-A3B

<!-- rates:model Qwen 3.6 35B-A3B -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [none](results.md#no-graphics-card) | 12 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array | `D8E4` · the experts from the disk, 8 GB of them in RAM | 45-46 positions/s | 11.7-12.7 tokens/s after 1k | — | v0.20.0 |
| [none](results.md#no-graphics-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every expert in RAM | 65-68 positions/s | 16.1 tokens/s after 2k | — | v0.20.0 |
| [none](results.md#no-graphics-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · every expert in RAM | 28.0 positions/s | 8.7 tokens/s after 2k | — | v0.20.0 |
| [8 GB · RTX 5060 Ti, 7.8 GB free](results.md#an-8-gb-card) | 32 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 1.75 GB tier | 94.9 positions/s | 14.34 tokens/s after 100k | 262,144 | v0.22.0 |
| [8 GB · RTX 5060 Ti, 7.8 GB free](results.md#an-8-gb-card) | 32 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 4 GB tier | 164 positions/s | 52.2 tokens/s after 2k | — | v0.21.0 |
| [12 GB · RTX 5060 Ti, 11.6 GB free](results.md#a-12-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 6.75 GB tier | 113 positions/s | 51.8 tokens/s after 2k | — | v0.11.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, an 11.75 GB tier | 194 positions/s | 59.4 tokens/s after 2k | 32,768 | v0.21.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 9.5 GB tier | 195-206 positions/s | 61.1-61.4 tokens/s after 2k | 262,144 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 9.5 GB tier | 185-204 positions/s | 60.6-61.3 tokens/s after 2k | 262,144 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 9.5 GB tier | 128.9 positions/s | 15.29 tokens/s after 100k | 262,144 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 9.5 GB tier | 125.8 positions/s | 15.21 tokens/s after 100k | 262,144 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 9.5 GB tier | 207 positions/s | 32.4 tokens/s after 32k | 262,144 | v0.21.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 28 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, an 8 GB tier | 174 positions/s | 59.0 tokens/s after 2k | — | v0.21.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, no tier | 61.3 positions/s | 29.4 tokens/s after 2k | — | v0.20.0 |
| [16 GB · RTX 5070 Ti](results.md#a-16-gb-card) | 32 GB | Ryzen 7 5800X (8 cores) | — | `D8E4` · the experts in RAM, an 11 GB tier | 155 positions/s | 68.3 tokens/s after 2k | — | v0.11.0 |
| [16 GB · RTX 5070 Ti, natively on Windows](results.md#a-16-gb-card) | 32 GB | Ryzen 7 5800X (8 cores) | — | `D8E4` · the server's setup | — | 48 tokens/s in the chat | — | v0.21.2 |
| [16 GB · MI50](results.md#a-16-gb-card) | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a 9 GB tier, the prompt streamed onto the card 4,096 rows a slice (`auto`) | 111.3 positions/s | 29.75 tokens/s after 100k | 262,144 | v4.0.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a 9 GB tier, the prompt streamed onto the card 4,096 rows a slice (`auto`) | 420.2 positions/s | 45.38 tokens/s after 2k | 262,144 | v4.0.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · on the card | 379 positions/s | 88 tokens/s after 2k | — | v0.21.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · on the card | 132 positions/s | 54.8 tokens/s after 32k | — | v0.21.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, no tier | 116 positions/s | 32.1-32.8 tokens/s after 2k | — | v0.20.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a 4 GB tier, the prompt streamed | 450 positions/s | 37.6 tokens/s after 2k | — | v0.20.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 8 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk | 32 positions/s | 11.9 tokens/s after 1k | — | v0.3 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 6 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk | 31 positions/s | 10.2 tokens/s after 1k | — | v0.3 |
| [2× 16 GB · MI50](results.md#two-cards-or-more) | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every layer over both cards, the experts in RAM, a 12.5 GB tier on each | 85.9 positions/s | 32.22 tokens/s after 100k | 262,144 | v0.24.0 |
| [2× 16 GB · MI50](results.md#two-cards-or-more) | 125 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every layer over both cards, the experts in RAM, a 12.5 GB tier on each | 251-256 positions/s | 46.0 tokens/s after 2k | 262,144 | v0.24.0 |
| [16 GB · RTX 5060 Ti, OpenCL 1.2](results.md#an-older-card-or-an-integrated-gpu) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, no tier | 37.1 positions/s | 23.0 tokens/s after 2k | — | v0.20.0 |
<!-- /rates -->

With a tier — part of the card holding the experts used most — the 35B reads a prompt 1.7 times as fast as v0.11.1 did
on the RTX 5060 Ti; v0.21.0 no longer pins the experts' RAM for the card (`experts_register`), which read prompts a
little faster again (194 positions a second against 182) and answered after a short prompt 1-4% lower. Which experts
the tier holds follows when its copies land, so a tier's rate varies from run to run, and over an answer it warms. On an
8 GB card's room the tier is 4 GB (3.5 GB with v0.11.1, 48.8 tokens a second; 2 GB with v0.8.0, 42.2); on a 12 GB card's
room the rows ran with the experts in 62 GB of RAM, and with AVX2's bodies alone (as a CPU without AVX-512 has) it answers
12% slower. Streamed (`stream`), a layer's experts cross to the card once for the whole prompt
(`measurements/2026-10-25_nn115_qwen_router_rows_node03.md`). With its experts from the disk and a small cache the next
layer's experts are read ahead (`experts_ahead`, v0.22.0): with a 3 GB cache 16.4 tokens a second becomes 19.8
(`measurements/2026-10-28_expert_prediction_node03.md`). The CPU alone with only AVX2 (`SILVANN_CPU_AVX512=0`) read a
145-position prompt at 17.1 positions a second and answered at 1.8 tokens. In the chat: 72 tokens a second on the RTX
5060 Ti with its tier, 62.3 on an 8 GB card's room, 69.9 on a 12 GB card's, 30.4 without a tier, 9.2 on the CPU alone.
Over two 16 GB MI50s (`"num_cards": 2`, a 12.5 GB tier on each) it reads a 100,000-token prompt 1.30 times as fast as
one of them alone with its 10 GB tier, and answers after it 1.18 times as fast; after a 2,000-token prompt the one card
is the faster, by about 10% (`measurements/2026-10-29_qwen36_35b_two_16gb_mi50_node03.md`).

## Qwen 4 35B-A3B

<!-- rates:model Qwen 4 35B-A3B -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [8 GB · MI50 16 GB, 8 GiB held](results.md#an-8-gb-card) | 8 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows (0.9 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 260.8 positions/s | 14.60 tokens/s after 2k | 47,104 | v4.0.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 56 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts and the n-gram table in RAM, a 0.25 GB tier lent the cache's unreached rows (5.0 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 409.0 positions/s | 26.50 tokens/s after 2k | 261,120 | v4.0.0 |
| [8 GB · RTX 5060 Ti 16 GB, 7.5 GiB held](results.md#an-8-gb-card) | 8 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk, a tier lent the cache's unreached rows (1.8 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 417.7 positions/s | 15.11 tokens/s after 90k | 94,208 | v3.0.0 |
| [8 GB · RTX 5060 Ti 16 GB, 7.5 GiB held](results.md#an-8-gb-card) | 8 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows, the prompt 1,024 positions a step, streamed onto the card 16,384 rows a slice (`auto`) | 728.7 positions/s | 19.09 tokens/s after 20k | 48,128 | v4.0.0 |
| [8 GB · RTX 5060 Ti 16 GB, 7.5 GiB held](results.md#an-8-gb-card) | 8 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows, the prompt 1,024 positions a step, streamed onto the card 4,096 rows a slice (`auto`: 16,384 halved for the context) | 490.6 positions/s | 17.05 tokens/s after 90k | 94,208 | v4.0.1 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts and the n-gram table in RAM, a tier lent the cache's unreached rows (4.7 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 649.4 positions/s | 33.75 tokens/s after 100k | 247,808 | v4.0.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts and the n-gram table in RAM, an 11 GB tier, the prompt streamed onto the card 4,096 rows a slice (`auto` at a context of 17,288) | 620.1 positions/s | 51.78 tokens/s after 16k | 17,288 | v3.0.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts and the n-gram table in RAM, a tier lent the cache's unreached rows (4.7 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 840.2 positions/s | 35.93 tokens/s after 20k | 247,808 | v4.0.0 |
<!-- /rates -->

Qwen's mixture of experts of Qwen 3.6 35B-A3B's shape — 35 B parameters, 3 B a token; 40 layers, 10 of them attending the
whole context and 30 linear (DeltaNet); 256 experts of which a position takes 8, beside a shared one — with Qwen 3.8
Flash-Next's additions: four residual streams mixed by hyper-connections, a per-layer embedding, and an n-gram memory, a
table of 160,003,584 rows read a few rows a position. The table is kept as Qwen's FP8 release stores it, E4M3 bytes and
one scale (19 GB), and its rows are decoded on the CPU as they are read — from RAM or from the disk. It runs on
Flash-Next's runtime, its context up to 1,048,576 positions. The text model only: the vision encoder and the multi-token
prediction head are not included. Checked against Hugging Face's own model: the token after a test prompt and the six
after it are the original's.

## Qwen 3.5 122B-A10B

<!-- rates:model Qwen 3.5 122B-A10B -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [8 GB · RTX 5060 Ti, 8 GB held](results.md#an-8-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk | 19.0 positions/s | 7.8 tokens/s after 1k | 33,792 | v0.19.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 30 GB cache | 17.6 positions/s | 5.65 tokens/s after 100k | 110,000 | v0.22.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk (`auto`) | 20.1-20.2 positions/s | 8.03 tokens/s after 2k | 110,000 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 6.75 GB tier (`auto`) | 61.9-62.5 positions/s | 16.14-16.27 tokens/s after 2k | 110,000 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 6.75 GB tier (`auto`) | 39.9 positions/s | 8.17 tokens/s after 100k | 110,000 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk (`auto`) | 17.0 positions/s | 5.42 tokens/s after 100k | 110,000 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 28 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk | 18.8 positions/s | 7.5 tokens/s after 1k | — | v0.19.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 61 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 7.75 GB tier | 56.2 positions/s | 15.9 tokens/s after 2k | 32,768 | v0.21.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, no tier | 48-50 positions/s | 12.7-15.4 tokens/s after 2k | — | v0.20.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 80 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a 24 GB tier | 91-94 positions/s | 25.0 tokens/s after 2k | — | v0.20.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 32 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk | 33.4 positions/s | 7.8 tokens/s after 1k | — | v0.20.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 16 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk | 31.2 positions/s | 5.6-5.9 tokens/s after 1k | — | v0.20.0 |
| [32 GB · MI50, OpenCL 2.0](results.md#an-older-card-or-an-integrated-gpu) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, an 18 GB tier | 49-51 positions/s | 13.5 tokens/s after 2k | — | v0.20.0 |
<!-- /rates -->

Its `D8E4` rows were measured again with v0.20.0, two runs each (`measurements/2026-10-26_v0200_r730_rows_node03.md`), as
v0.18.1's were when the `D4E4` pack was retired: the prompts read 11-63% faster, the answers within a few percent. Its
dense part takes 4.66 GB of a card against the retired `D4E4`'s 2.37, so with its experts in RAM its tier is smaller. With
62 GB the server reads its experts from the disk unless its config says `"experts_from": "ram"`: they (54 GB), the
server's own memory beside them and the spare miss what the system has free by under a gigabyte (from the disk 10.0
tokens a second after a prompt, 9.7 in the chat; from RAM 15.9 and 17.5). From the disk its cache keeps 83-86% of a
token's experts with 28-32 GB, 72% with 16 GB (249-492 MB read a token). Holding the disk to 5 GB/s did not change its
answer; to 2.5 GB/s it slowed its prompt by 25%. Through OpenCL 2.0 a card allocates at most 85% of itself at once.

## Qwen 3.8 Flash-Next

<!-- rates:model Qwen 3.8 Flash-Next -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk (`auto`) | 29.2-29.4 positions/s | 10.61-10.64 tokens/s after 2k | — | main |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk (`auto`) | 55.2 positions/s | 10.04 tokens/s after 100k | 196,608 | v1.8.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 14 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk (`auto`), from a 100k checkpoint | 42.6 positions/s | 7.89 tokens/s after 100k | 196,608 | v1.8.1 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 12 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows, the prompt 1,024 positions a step, streamed onto the card 16,384 rows a slice (`auto`) | 270.1 positions/s | 6.66 tokens/s after 100k | 126,976 | v4.0.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 16 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk, the prompt a chunk at a time (`stream` false) | 53.7 positions/s | 8.24 tokens/s after 100k | 196,608 | v1.9.2 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 16 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk, the prompt streamed onto the card 4,096 rows a slice (`auto`) | 137.7 positions/s | 8.77 tokens/s after 20k | 175,104 | v1.9.3 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 16 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk, the prompt a chunk at a time (`stream` false) | 69.6 positions/s | 8.90 tokens/s after 20k | 196,608 | v1.9.2 |
| [16 GB · MI50](results.md#a-16-gb-card) | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts from the disk, a 50 GB cache (`auto`), from a 100k checkpoint | 31.8 positions/s | 12.15 tokens/s after 100k | 205,824 | v1.8.1 |
| [16 GB · MI50](results.md#a-16-gb-card) | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts and the n-gram table from the disk, a 50 GB cache, a 0.25 GB tier lent the cache's unreached rows (3.1 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 270.4 positions/s | 13.28 tokens/s after 100k | 137,216 | v4.0.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts from the disk, a 50 GB cache, the prompt a chunk at a time (`stream` false) | 54.1 positions/s | 12.31 tokens/s after 100k | 205,824 | v1.9.1 |
| [16 GB · MI50](results.md#a-16-gb-card) | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts from the disk, a 50 GB cache, a 0.25 GB tier lent the cache's unreached rows (4.4 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 206.1 positions/s | 15.43 tokens/s after 20k | 192,512 | v1.13.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts from the disk, a 50 GB cache, the prompt a chunk at a time (`stream` false) | 73.3 positions/s | 14.31 tokens/s after 20k | 205,824 | v1.9.1 |
| [16 GB · MI50](results.md#a-16-gb-card) | 32 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts from the disk, a 24 GB cache (`auto`), from a 100k checkpoint | 29.2 positions/s | 11.57 tokens/s after 100k | 205,824 | v1.8.1 |
| [16 GB · MI50](results.md#a-16-gb-card) | 16 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts from the disk, a 10 GB cache (`auto`) | 54.4 positions/s | 6.63 tokens/s after 2k | 205,824 | v1.8.1 |
| [8 GB · MI50 16 GB, 8 GiB held](results.md#an-8-gb-card) | 16 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts from the disk, a 10 GB cache (`auto`) | 54.1 positions/s | 6.80 tokens/s after 2k | 29,696 | v1.8.1 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk (`auto`) | 68.5 positions/s | 10.91 tokens/s after 100k | 196,608 | v1.8.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 9.5 GB tier | 28.6 positions/s | 12.66-12.73 tokens/s after 2k | — | main |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | — | `D8E4` · the experts in RAM, a 9.5 GB tier (`auto`) | 83.8 positions/s | 18.22-18.25 tokens/s after 2k | — | main |
| [16 GB · MI50](results.md#a-16-gb-card) | 32 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array | `D8E4` · the experts from the disk (`auto`) | 37.3-38.0 positions/s | 11.82-11.84 tokens/s after 2k | — | main |
| [16 GB · MI50](results.md#a-16-gb-card) | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, a 10 GB tier (`auto`) | 81.0-82.2 positions/s | 21.37-21.55 tokens/s after 2k | — | main |
| [8 GB · MI50 16 GB, 8 GiB held](results.md#an-8-gb-card) | 128 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · the experts in RAM, no tier; the n-gram table in RAM (`auto`) | 70.6 positions/s | 12.81 tokens/s after 2k | 40,960 | v0.29.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 12 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram table from the disk, a 0.25 GB tier lent the cache's unreached rows, the prompt 1,024 positions a step, streamed onto the card 16,384 rows a slice (`auto`) | 286.0 positions/s | 8.13 tokens/s after 20k | 126,976 | v4.0.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts and the n-gram table from the disk, a 50 GB cache, a 0.25 GB tier lent the cache's unreached rows (3.1 GB), the prompt streamed onto the card 16,384 rows a slice (`auto`) | 255.0 positions/s | 13.49 tokens/s after 20k | 137,216 | v4.0.0 |
<!-- /rates -->

The lineup's middle model — a 16 GB card, 16 GB of RAM or more and a fast NVMe drive. A mixture of 512 experts, 10 of them a
token's, over 48 layers (36 linear attention, 12 full attention), with an n-gram memory as DeepSeek's: its table (48 GB)
stays on the disk and is read a row at a time as each token asks for it, so the pack belongs on an NVMe drive — a fast
drive, not more RAM, is what the table wants. Its routed experts (57 GB) run on the CPU: in RAM where they fit beside the
server, otherwise read from the disk into a cache in RAM, the ones used most kept. Past about 2,048 positions its attention
reads the positions an indexer chooses, so a conversation reaches the model's own length, 262,144 positions.

On the same home machine as the 122B — a 16 GB card, 32 GB of RAM, the experts from the disk — it answers 1.30× as fast
(10.6 tokens a second against 8.1) and reads a prompt 1.45× as fast; with 62 GB, the experts in RAM, 1.10× (18.2 against
16.6) (`measurements/2026-11-08_middle_row_tier_from_disk_precision.md`). A tier on the card fed from the disk's cache
takes it to 12.7 tokens a second at 32 GB; the server does not choose that setup on its own yet, so a config names it:

```json
{"options": {"experts_from": "disk", "card_experts_gb": 9.5}}
```

On the precision's 16 GB card a 9.5 GB tier boots beside a 2,384-position context and 10 GB does not. With `multi_user` "yes" it answers a
conversation on each card, each card a tier of its own — 2.02× one conversation's tokens a second on two 16 GB cards
([`results.md`](results.md#several-conversations-at-once)) — or two on one card, with no tier.

## GLM 5.3 Flash

<!-- rates:model GLM 5.3 Flash -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [none](results.md#no-graphics-card) | 60 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 6.4 positions/s | 1.4 tokens/s after 1k | — | v0.21.2 |
| [none](results.md#no-graphics-card) | 30 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 6.8 positions/s | 1.2 tokens/s after 1k | — | v0.21.2 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 14 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, the next layer's read ahead, `experts_int8` | 9.1 positions/s | 2.21 tokens/s after 100k | 110,000 | v0.22.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 0.5 GB tier lent the cache's unreached rows (4.4 GB), `experts_int8` | 14.2 positions/s | 2.98 tokens/s after 100k | 430,080 | v1.8.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 0.5 GB tier lent the cache's unreached rows (3.1 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 102.6 positions/s | 2.94 tokens/s after 100k | 302,080 | v1.9.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 16 GB | Xeon W-2123 (4 cores) | NVMe array (4 drives) | `D8E4` · the experts from the disk, a 12 GiB cache, the next layer's read ahead, `experts_int8` | — | 2.31 tokens/s after 256 | 32,768 | v0.22.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk (`auto`), `experts_int8` | 8.6-8.7 positions/s | 3.65-3.68 tokens/s after 2k | 110,000 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk (`auto`), `experts_int8` | 8.2-8.7 positions/s | 2.51-2.94 tokens/s after 2k | 110,000 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk (`auto`), `experts_int8` | 9.3 positions/s | 2.90 tokens/s after 100k | 110,000 | v0.24.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 60 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 10.8 positions/s | 3.1 tokens/s after 1k | — | v0.20.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 11.0 positions/s | 2.3 tokens/s after 1k | — | v0.20.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 28 GB | Xeon W-2123 (4 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 11.1 positions/s | 2.2 tokens/s after 1k | — | v0.20.0 |
| [16 GB · MI50](results.md#a-16-gb-card) | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts from the disk on both sockets, a 0.5 GB tier lent the cache's unreached rows, the prompt streamed onto the card (`auto`) | 62.7 positions/s | 1.99 tokens/s after 20k | 344,064 | v1.9.1 |
| [16 GB · MI50](results.md#a-16-gb-card) | 58 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · the experts from the disk on one socket, a 0.5 GB tier lent the cache's unreached rows (3.1 GB), the prompt streamed onto the card 4,096 rows a slice (named: `experts_from` `disk`, `sockets` 1, `card_experts_gb` 0.5, `stream` 4096) | 50.2 positions/s | 2.19 tokens/s after 100k | 302,080 | v4.0.0 |
| [2× 16 GB · MI50](results.md#two-cards-or-more) | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · every layer over both cards, the experts from the disk on both sockets, a 0.5 GB tier lent the cache's unreached rows, the prompt streamed onto the cards (`auto`) | 63.5 positions/s | 2.62 tokens/s after 20k | 753,664 | v1.9.1 |
| [2× 16 GB · MI50](results.md#two-cards-or-more) | 62 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 3.6 GB/s | `D8E4` · every layer over both cards, the experts from the disk on one socket, a 0.5 GB tier lent the cache's unreached rows, the prompt a chunk at a time (`stream` false) | 10.6 positions/s | 2.46 tokens/s after 20k | 882,688 | v1.9.1 |
| [16 GB · MI50 32 GB, 16 GiB held](results.md#a-16-gb-card) | 150 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every expert in RAM, a 1.5 GB tier, `experts_int8` | 49.6 positions/s | 9.2 tokens/s after 1k | 300,000 | v0.20.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 9 GB/s | `D8E4` · the experts from the disk, a 30 GB cache, the next layer's read ahead, `experts_int8` | — | 3.31 tokens/s after 256 | 576 | v0.22.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 9 GB/s | `D8E4` · the experts from the disk, an 8 GB cache, the next layer's read ahead, `experts_int8` | — | 2.18 tokens/s after 256 | 576 | v0.22.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 160 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every expert in RAM, a 9.5 GB tier, `experts_int8` | 72.1 positions/s | 9.86 tokens/s after 100k | 1,048,576 | v0.22.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 1.5 TB (PMem 100) | 2× Xeon Gold 6252 (48 cores) | — | `D8E4` · every expert in RAM, a 9.75 GB tier, `experts_int8` | 50.6 positions/s | 10.59 tokens/s after 100k | 110,000 | v0.24.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 1.5 TB (PMem 100) | 2× Xeon Gold 6252 (48 cores) | — | `D8E4` · every expert in RAM, a 9.75 GB tier, `experts_int8` | 33.4-34.3 positions/s | 11.6-11.8 tokens/s after 2k | 110,000 | v0.24.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 150 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every expert in RAM, a 17.75 GB tier, `experts_int8` | 54 positions/s | 10.8 tokens/s after 1k | 300,000 | v0.20.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 128 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe, 5 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 13.2 positions/s | 5.7 tokens/s after 1k | — | v0.3 |
| [2× 32 GB · MI50](results.md#two-cards-or-more) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every layer over both cards, every expert in RAM, a 14 GB tier on each, `experts_int8` | 54.6-56.4 positions/s | 11.2-11.3 tokens/s after 2k | 1,048,576 | v0.21.0 |
| [2× 32 GB · MI50](results.md#two-cards-or-more) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every layer over both cards, every expert in RAM, a 14 GB tier on each, `experts_int8` | 74.4 positions/s | 11.2 tokens/s after 100k | 1,048,576 | v0.22.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 384 GB (DDR4-2133) | 2× Xeon Gold 6252 (48 cores) | — | `D8E4` · every expert in RAM, an 8.5 GB tier lent the cache's unreached rows (11.0 GB), the prompt streamed onto the card 4,096 rows a slice (`auto`) | 122.2 positions/s | 13.56 tokens/s after 20k | 1,048,576 | v3.0.0 |
| [2× 32 GB · MI50](results.md#two-cards-or-more) | 384 GB (DDR4-2133) | 2× Xeon Gold 6252 (48 cores) | — | `D8E4` · every layer over both cards, every expert in RAM, a 13 GB tier on each, the prompt streamed onto both 4,096 rows a slice (`auto`) | 183.8 positions/s | 15.77 tokens/s after 20k | 1,048,576 | v3.0.0 |
| [6× 32 GB · MI50 over two machines](results.md#two-cards-or-more) | — | 2× Xeon E5-2680 v4 (28 cores) and an EPYC | — | `D8E4` · a ring of six, every expert on the cards, `experts_int8` | — | 20.1 tokens/s after short | 1,048,576 | v0.22.0 |
<!-- /rates -->

With its experts on the CPU GLM reads a prompt a chunk of 1,024 positions at a time through each layer, so each expert is
read about once a chunk and runs over every position that picked it. A row from the disk starts cold: reading the
prompt is also when the experts are first read into memory. Its rate follows how much of a token's experts the RAM
holds: 58-61% of them with 28-32 GB, 78% with 60 GB, 97% with 128 GB — 2-3 tokens a second until most of them fit, then
about 10. The next layer's experts read ahead (`experts_ahead`, v0.22.0) are +12-19% there: on a 16 GB machine 1.94
tokens a second becomes 2.31 (`measurements/2026-10-28_nn138_glm_16gb_precision.md`). A tier starts empty; the prompt
fills most of it, and the answer climbs as the rest fills. Over two MI50s (`"num_cards": 2`) every layer splits over
both. On the CPU alone its dense part takes 9.6 GB
of the RAM, so 30 GB is its least. In the chat on the RTX 5060 Ti from the disk: 2.4 tokens a second with 28 GB, 2.5 with
32, 3.25 with 60; over two MI50s 12.7-14.5. Its experts on the cards of six MI50s over two machines answer at 20.1
(`measurements/2026-10-28_glm_small_kernels_node03.md`).

## ERNIE 5.5 Flash Preview

<!-- rates:model ERNIE 5.5 Flash Preview -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 0.25 GB tier, the prompt streamed onto the card 16,384 rows a slice (`auto`) | 199.7 positions/s | 4.97 tokens/s after 100k | 120,832 | v4.0.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 188 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every expert in RAM, a 6 GB tier, the prompt as rows of 128 streamed onto the card 1,024 rows a slice (`stream`) | 72.0-72.2 positions/s | 10.38-10.44 tokens/s after 3k | 4,096 as run | v3.0.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 188 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every expert in RAM, a 6 GB tier, the prompt as rows of 128 streamed onto the card 1,024 rows a slice (`stream`) | 51.5 positions/s | 9.24 tokens/s after 100k | 102,400 | v3.0.2 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 188 GB | 2× Xeon E5-2680 v4 (28 cores) | — | `D8E4` · every expert in RAM, a 6 GB tier, the prompt as rows of 128 | 37.0-37.6 positions/s | 10.09-10.49 tokens/s after 3k | 4,096 as run | v3.0.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 384 GB (DDR4-2666) | 2× Xeon Gold 6252 (48 cores) | — | `D8E4` · every expert in RAM, a 7.5 GB tier on the card, the prompt streamed onto the card 16,384 rows a slice (`auto`), the decode after a 2,000-token warm decode | 109.1 positions/s | 10.83 tokens/s after 100k | 1,048,576 | v4.0.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 32 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 0.25 GB tier, the prompt streamed onto the card 16,384 rows a slice (`auto`) | 216.1 positions/s | 4.96 tokens/s after 20k | 120,832 | v4.0.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 384 GB (DDR4-2666) | 2× Xeon Gold 6252 (48 cores) | — | `D8E4` · every expert in RAM, a 7.5 GB tier on the card, the prompt streamed onto the card 16,384 rows a slice (`auto`), the decode after a 2,000-token warm decode | 130.2 positions/s | 11.27 tokens/s after 20k | 1,048,576 | v4.0.0 |
<!-- /rates -->

Baidu's mixture of experts: 43 layers over four residual streams mixed by hyper-connections, 512 experts of which a
position takes 10 beside a shared one, the first layer a dense MLP in their place. Its attention reads one latent a
position: in 37 layers the last 128 positions and a latent pooled from every 128 before them, and in every seventh layer
the whole context — past 2,176 positions, the 2,048 older ones its indexer chooses. The pack is made from Baidu's BF16
release. Its routed experts (135 GB) run on the CPU, from RAM or read from the disk, and a card's tier of the ones
picked most (`card_experts_gb`) computes its share of them beside it; the rest of the model is the card's. A
conversation may reach the model's own length, 1,048,576 positions; it has been run to 3,142.

Its program is the model package's verbs (`ai_baidu__ernie_5_5`) over nn's words, a prompt read as rows of 128
positions. `stream` reads a prompt a layer at a time over a slice of eight such chunks beside a tier, each expert
crossing to the card once a slice and computed there: on an Instinct MI50 32 GB beside two Xeon E5-2680 v4, every expert
in 188 GB of RAM and a 6 GB tier, a 3,043-position prompt at 72.0 – 72.2 positions a second against 37.0 – 37.6 without
it, the answer after it at 10.1 – 10.5 tokens a second either way (two rounds, the arms interleaved:
`measurements/2026-12-16_v300_ernie_node-01.md`). The tier speeds the answer by half: after a
527-position prompt, 11.3 – 11.4 tokens a second with 6 GB of it against 7.2 – 7.5 with none, on an earlier tree of this
release (`measurements/2026-12-10_nn264_ernie55_rows_tier_rates_node-01.md`). `words` writes each layer in the program
over nn's own words in place of the package's verbs; the package's verbs are the default. Its options are in
[`config.md`](config.md#ernie-55-flash-previews-options); the rows above name every one of theirs, and what the boot
chooses for ERNIE by itself has not been measured yet.

Checked against a reference in torch on the CPU over Baidu's checkpoint: 56 checks, none failed, by default and with a 6
GB tier and `stream` — the prompt read as rows 0.033 and 0.059 from the same prompt read a position at a time, nearer
than a position at a time is to the reference (0.119), and over a 3,142-position prompt the next token the reference's.
Against Baidu's BF16 release over a six-token prompt the pack stands nearer it than Baidu's own quantised release (FP8,
and MXFP4 experts): its last logits over BF16's top five 10.7 % from them against 26.2 %, and the next token BF16's in
both (`measurements/2026-12-09_nn264_ernie55_first_runs_node-01.md`). Its chat is Baidu's own template, the thinking on
or off, and it calls the tool in its own format.

`silvann list` offers its pack, in GLM 5.3 Flash's place (`download-model silvann_tq_D8E4_ernie_5.5_flash_preview`).
The Python that loads its weights and binds the names its program reads travels in the pack too, beside the program
(`lisp/v3.0.0/silvann_model_loader.py`), and the engine runs it only once you have said yes to that file:
the UI asks before it starts the server — "This model is not recognised: do you really want to execute its Python
initializer?" — with its code a click away; a server started at a terminal asks there, and `--run-model-loader` answers
yes ahead. The yes is kept for the file's bytes (`.silvann_model_loaders.json` beside the model folders), and a file
that changes is asked about again.

It has run on one MI50 32 GB with every expert in RAM. Not yet: the CPU alone, its experts from the disk beside a tier,
several cards, an NVIDIA card, Windows.

## DeepSeek-V4.1-Flash

<!-- rates:model DeepSeek-V4.1-Flash -->
| GPU | RAM | CPU | Disk | Setup | Prefill | Decode | Max context | Version |
|---|---|---|---|---|---|---|---|---|
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 1.5 TB (PMem 100) | 2× Xeon Gold 6252 (48 cores) | — | `D8E4` · every expert in RAM, a CPU worker a socket, `experts_int8` | 27.6-29.5 positions/s | 10.9-11.6 tokens/s after 2k | 2,320 as run | v0.25.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 188 GB + 1.5 TB PMem 100 (App Direct) | 2× Xeon Gold 6252 (48 cores) | PMem 100, a socket's each | `D8E4` · the experts from each socket's PMem, a CPU worker a socket, a 17.75 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`), `experts_int8` | 39.6 positions/s | 6.30 tokens/s after 100k | 1,048,576 | v1.9.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 384 GB (DDR4-2666) | 2× Xeon Gold 6252 (48 cores) | NVMe (the n-gram tables) | `D8E4` · every expert in RAM, a CPU worker a socket, a 15.75 GB tier on the card, the prompt streamed onto the card 8,192 rows a slice, the n-gram tables from the disk (`sockets` 2 and `experts_from` `ram` named, the rest `auto`), the decode after a 2,000-token warm decode | 81.5 positions/s | 12.13 tokens/s after 100k | 1,048,576 | v4.0.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 188 GB + 1.5 TB PMem 100 (App Direct) | 2× Xeon Gold 6252 (48 cores) | PMem 100, a socket's each | `D8E4` · the experts from each socket's PMem, a CPU worker a socket, a 17.75 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`), the decode after 512 tokens, `experts_int8` | 38.1 positions/s | 7.79 tokens/s after 100k | 1,048,576 | v1.9.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 188 GB + 1.5 TB PMem 100 (App Direct) | 2× Xeon Gold 6252 (48 cores) | PMem 100, a socket's each | `D8E4` · the experts from each socket's PMem, a CPU worker a socket, a 17.75 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`), `experts_int8` | 31.4 positions/s | 7.56 tokens/s after 2k | 1,048,576 | v1.9.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 188 GB | 2× Xeon Gold 6252 (48 cores) | NVMe RAID0 of two | `D8E4` · the experts from the disk, a CPU worker (`sockets` 1), a 17.75 GB tier, the prompt streamed onto the card 4,096 rows a slice | 47.4 positions/s | 6.11 tokens/s after 20k | 1,048,576 | v1.9.4 |
| [2× 32 GB · MI50](results.md#two-cards-or-more) | 188 GB | 2× Xeon Gold 6252 (48 cores) | NVMe RAID0 of two | `D8E4` · every layer over both cards (`cards`), the experts from the disk, a 21.25 GB tier on each, the prompt streamed onto both 4,096 rows a slice | 47.5 positions/s | 6.80 tokens/s after 20k | 1,048,576 | v1.10.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 7.25 GB tier on the card, `experts_int8` | 8.4-8.5 positions/s | 4.20-4.25 tokens/s after 2k | — | v1.8.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 3.75 GB tier on the card, `experts_int8` | 7.1 positions/s | 3.61 tokens/s after 100k | 1,048,576 | v1.8.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 2 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`), `experts_int8` | 46.7 positions/s | 3.64 tokens/s after 100k | 1,048,576 | v1.9.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 2 GB tier on the card, the prompt streamed onto the card 4,096 rows a slice (`auto`) | 46.1 positions/s | 3.51 tokens/s after 100k | 1,048,576 | v1.9.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram tables from the disk, a 0.75 GB tier on the card — the slot for the prompt —, the prompt streamed onto the card 8,192 rows a slice (`auto`) | 92.6 positions/s | 3.46 tokens/s after 100k | 768,000 | v4.0.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts from the disk, a 50 GB cache of them in RAM, `experts_int8` | 8.2 positions/s | 2.53-2.56 tokens/s after 1k | — | v1.0.0 |
| [none](results.md#no-graphics-card) | 60 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 3.4 positions/s | 1.2 tokens/s after 1k | — | v0.21.2 |
| [none](results.md#no-graphics-card) | 30 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 3.1 positions/s | 0.7 tokens/s after 1k | — | v0.21.2 |
| [12 GB · MI50 32 GB, 20 GiB held](results.md#a-12-gb-card) | 60 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 8.2 positions/s | 2.7 tokens/s after 1k | — | v0.21.2 |
| [12 GB · MI50 32 GB, 20 GiB held](results.md#a-12-gb-card) | 30 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 7.7 positions/s | 2.4 tokens/s after 1k | — | v0.21.2 |
| [16 GB · MI50 32 GB, 16 GiB held](results.md#a-16-gb-card) | 60 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 9.8-11.0 positions/s | 2.3-2.8 tokens/s after 1k | — | v0.21.2 |
| [16 GB · MI50 32 GB, 16 GiB held](results.md#a-16-gb-card) | 30 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 7.4-7.6 positions/s | 2.4-2.6 tokens/s after 1k | — | v0.21.2 |
| [16 GB · MI50 32 GB, 16 GiB held](results.md#a-16-gb-card) | 14 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, `experts_int8` | 7.1-7.7 positions/s | 1.4-1.8 tokens/s after 1k | — | v0.21.2 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 251 GB | 2× Xeon E5-2680 v4 (28 cores) | NVMe array, 6.6 GB/s | `D8E4` · the experts from the disk, every byte of RAM the cache, `experts_int8` | 14.3-14.5 positions/s | 4.7-5.0 tokens/s after 1k | — | v0.21.2 |
| [2 × 32 GB · MI50](results.md#two-cards-or-more) | 384 GB (DDR4-2133) | 2× Xeon Gold 6252 (48 cores) | NVMe (the n-gram tables) | `D8E4` · every expert in RAM (253 GB), a 23 GB tier on each card, the n-gram tables from the disk | 32.65 positions/s | 12.55 tokens/s after 1k | 4,096 as run | v3.0.0 |
| [16 GB · RTX 5060 Ti](results.md#a-16-gb-card) | 62 GB | Xeon W-2123 (4 cores) | NVMe array, 5.7 GB/s | `D8E4` · the experts and the n-gram tables from the disk, a 0.75 GB tier on the card — the slot for the prompt —, the prompt streamed onto the card 8,192 rows a slice (`auto`) | 103.0 positions/s | 3.14 tokens/s after 20k | 768,000 | v4.0.0 |
| [32 GB · MI50](results.md#a-24-or-32-gb-card) | 384 GB (DDR4-2666) | 2× Xeon Gold 6252 (48 cores) | NVMe (the n-gram tables) | `D8E4` · every expert in RAM, a CPU worker a socket, a 15.75 GB tier on the card, the prompt streamed onto the card 8,192 rows a slice, the n-gram tables from the disk (`sockets` 2 and `experts_from` `ram` named, the rest `auto`), the decode after a 2,000-token warm decode | 90.5 positions/s | 12.09 tokens/s after 20k | 1,048,576 | v4.0.0 |
<!-- /rates -->

DeepSeek's model reads text and pictures: its vision tower (32 blocks and the aligner, 464 MB in the pack's
`vision.pkl`) runs on the card in about 620 MB of it, a picture at most 1,024 tokens. Its routed experts are 272 GB (6.8 GB a layer,
40 layers) and run on the CPU: in RAM where they all fit beside the server, a spare and a tenth of the memory for the
system and the files it reads in place; otherwise read from the disk into a cache in RAM, an expert at a time straight
from the pack, the ones used most kept. Its n-gram memory's tables (203 GB) stay on the disk and are read a row at a time as
each token asks for them, so the disk should be an NVMe drive. A conversation reaches the model's own length,
1,048,576 positions: past 16,384, layer 20's candidate blocks choose where the later layers look, as DeepSeek's own
code does. Where RAM does not hold its experts, a card's tier of them is fed from the disk's cache, which then keeps
none of the experts the card holds, sized at boot as from RAM; its options are in
[`config.md`](config.md#deepseek-v41-flashs-options).

From the disk the R730's drives slowed themselves at 79-81 °C in every run, the spread between a row's lowest and
highest figure (`measurements/2026-10-27_nn133_deepseek_disk_node03.md`).

## The card's tier of experts

With a model's experts on the CPU from RAM, part of the card holds the experts used most — on by default, sized when
the server starts, or `card_experts_gb` in its config pins the size; the
card computes those while the CPU computes the rest, and the CPU copies an expert over while the card works, so a token
never waits for one. The rows above that name a tier are this; they ran on the machine's 256 GB of RAM, and the RAM they
name is what the experts and the process need, not a limit they were held to. With the experts read from the disk the
card's tier is fed from the cache in RAM, which then keeps none of the experts the card holds.
[`users.md`](users.md#the-cards-tier-of-experts) says how to set it.

## How long a conversation fits

The conversation's cache sits on the card from boot. A model's `configs/default.json` says `max_context` `"auto"`: as
many positions as the card holds beside the model, up to the model's own length, found when the server starts. A number
holds it there instead. The Qwen caches keep their first 256 positions and the latest 4,096 at full precision and the
rest at 8 bits; past the first 4,352, each 100 MB of the card holds about 10,000 more tokens of the 35B's conversation
and 3,200 of the 27B's. GLM 5.3 Flash's cache, a latent a position, is every position in halves: about 8,800 a 100 MB. Ministral 3's cache is every position at full precision —
about 625 positions a 100 MB: on a 16 GB card about 32,000 beside its `D4`. DeepSeek-V4.1-Flash keeps a window of 128
positions and compressed latents for the rest: about 90 MB for 16,384 positions, 5.5 GB for its whole length.

With a mixture-of-experts model's experts on the CPU, the whole length costs a short conversation nothing: the card's
tier of experts holds experts in the cache's rows no conversation has reached and gives them back as one grows
([`config.md`](config.md#the-context-and-the-tier-share-the-card)).
