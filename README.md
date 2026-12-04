# Qwen3.8 Flash-Next on 2x Tesla P100

Qwen3.8 Flash-Next (177B, 3B active) on Tesla P100s with [Scream-P100](https://github.com/Megla123/Scream-P100)'s
split engine: every layer is divided over the cards (attention and recurrent heads, every expert's FF width, the
output vocabulary), so they work on each token at the same time. The experts that do not fit in VRAM sit in a
page-locked RAM tier. This fork adds a three-card build with an even FF split, layer-by-layer read progress, and a
conversation cache that keeps long conversations on the GPUs or parks them on disk.

The numbers below are for the abliterated v2 build of UD-Q4_K_XL (the same layout as Unsloth's UD-Q4_K_XL).

![Qwen3.8 Flash-Next on 2x Tesla P100](docs/images/qwen38fn-2x.png)

## Results

2x Tesla P100-PCIE-16GB (PCIe 3.0 x16 / x16), Core i9-7900X, 92 GB DDR4.

| streams | story, total (each) | code, total | first token, short prompt |
| --- | ---: | ---: | ---: |
| 1 | **48.8** (49) | **51.7** | 0.10 s |
| 2 | **56.1** (29 / 29) | **53.4** | 1.49 s |
| 4 | **67.6** (18 / 18 / 18 / 19) | **52.0** | 3.50 s |

Against qwen38fn-3x on the same requests:

| streams | story total, this branch | story total, qwen38fn-3x | code total, this branch | code total, qwen38fn-3x |
| --- | ---: | ---: | ---: | ---: |
| 1 | 48.8 | 59.7 | 51.7 | 69.7 |
| 2 | 56.1 | 65.8 | 53.4 | 76.5 |
| 4 | 67.6 | 78.7 | 52.0 | 74.8 |

| prompt | read rate, this branch | first token | read rate, qwen38fn-3x | first token |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 607 tok/s | 3.4 s | 534 tok/s | 3.8 s |
| 8K tokens | 943 tok/s | 8.7 s | 1030 tok/s | 8.0 s |

## Run details

| | |
| --- | --- |
| Drafter | Strata's MTP draft layer (`--mtp <prep>/mtp-rt`), up to 4 drafts (`--spec 4`), n-gram lookup 15 |
| Drafts accepted | story 58% / code 84% |
| Tokens per verify window (1 / 2 / 4 streams) | story 2.11 / 2.10 / 1.69; code 3.57 / 3.54 / 2.74 |
| Context, K/V cache | 256K tokens, int8 |
| Experts in VRAM | 26.5% (52.6 GiB RAM tier), VRAM hit rate 83.9% |
| VRAM free a card after the load | 209 MiB / 209 MiB |
| System RAM, peak | engine 80.5 GiB (page-locked expert copies included), machine 83.0 of 91.7 GiB |
| Load time | 59 s |
| Sampling | greedy (temperature 0) |

## Settings

The exact command the numbers come from:

```sh
FNX_PF_STAGE_ALL=1 \
FNX_QSA_TILE=1 \
FNX_FOLD=7 \
FNX_P100_ATTN_DEC=1 \
FNX_CLOCK_K=3 \
FNX_PF_PREP=1 \
FNX_PF_LEND=1 \
FNX_PLE_RAM=0 \
FNX_SH_IN=0 \
FNX_PF_F16ACC=1 \
FNX_COPY_BLOCKS=16 \
FNX_DRAFT_CALL_MS=1.5 \
FNX_PF_TAIL_MIB=4096 \
FNX_MTP_EXPERTS=q4_0 \
FNX_PREFETCH_MIN_T=2 \
FNX_PF_STAGE_USED=768 \
FNX_ROUTE_PRIOR=0 \
FNX_PF_CONV=3 \
FNX_PREFETCH_WANT=2 \
FNX_PREFETCH=1 \
FNX_QSA_STAGE=1 \
FNX_PF_GDN_CHUNK=0 \
FNX_PF_MOE_Q8=0 \
FNX_PF_SP=1 \
CUDA_VISIBLE_DEVICES=0,1 \
FNX_DRAFT_STOP_ISO=engine/data/stop_iso_flash_next_ud_q4_k_xl.txt \
FNX_PF_STAGE_ROWS=256 \
FNX_EXPERT_PROFILE=engine/data/expert-routes.bin \
FNX_DRAFT_MIN_P=0.7 \
FNX_PF_JOBV=6 \
FNX_READ_WINDOWS=144 \
FNX_COPY_THREADS=256 \
FNX_PF_STAGE_MIB=1024 \
FNX_QSA_SEL=1 \
FNX_MTP_NORM_STREAMS=1 \
FNX_DMA_SPLIT=2 \
FNX_ROUND_MS=27 \
FNX_CKPT_EVERY=16384 \
FNX_DRAFT_ROW_MS=10 \
FNX_CKPTS=12 \
FNX_PF_ATTN_DEC=0 \
FNX_ARENA=1 \
FNX_EXPERT_RAM_GIB=52.6 \
FNX_P100_DMA=1 \
FNX_EXPERT_DYN_GIB=20.16 \
build2x/split/strata-split-2 \
  --serve \
  --native <models>/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --mtp <prep>/mtp-rt \
  --draft-vocab engine/data/draft_vocab_sl.bin \
  --max-context 262144 \
  --spec 4 \
  --lookup 15 \
  --conversation-cache-mib 4000 \
  --batch 4
```

On two cards 73% of the experts live in RAM: the 52.6 GiB tier is the largest that fits beside 4 slots (upstream's 51.6 GiB profile ran 215 MiB short of VRAM with 4 slots, and a smaller VRAM pool failed CUDA graph setup). The machine then has about 9 GB of RAM to spare.

## Building

As upstream's guide describes (CUDA 12 for `sm_60`, a llama.cpp checkout for ggml), with these options:

```sh
cmake -S . -B build2x -DCMAKE_BUILD_TYPE=Release -DSCREAM_ENGINE_DIR="$PWD/engine" \
  -DCMAKE_CUDA_ARCHITECTURES=60 -DSTRATA_SPLIT_ARCH=60 -DSTRATA_SPLIT_CARDS=2 -DSTRATA_SPLIT_NEXP=512 -DSTRATA_SPLIT_PF_JOB=96 \
  -DSTRATA_GGML_DIR=<llama.cpp checkout>
cmake --build build2x --target strata-split-2
```


## How it was measured

One client for every configuration (greedy, thinking off), a server started with `--batch 4`, and a distinct prompt
for every stream and test, so nothing is served from the conversation cache. Decode: a story (up to 400 tokens) and a
code task per stream; "total" is all streams together. Prompt reading: 2K and 8K tokens, one stream, one token out.
`--batch` decodes the streams together in each verify window; prompt reads take turns between windows, so a second
stream's read waits for the first.

## The branches

| branch | model | cards |
| --- | --- | --- |
| [`qwen38fn-3x`](../../tree/qwen38fn-3x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 3 |
| [`qwen38fn-2x`](../../tree/qwen38fn-2x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 2 |
| [`qwen4-3x`](../../tree/qwen4-3x) | Qwen4-35B-A3B UD-Q4_K_M | 3 |
| [`qwen4-2x`](../../tree/qwen4-2x) | Qwen4-35B-A3B UD-Q4_K_M | 2 |

Upstream's own README, with the full guide to the engine, is [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).
This fork follows upstream (Megla123/Scream-P100) and keeps its licence.
