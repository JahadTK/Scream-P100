# Qwen3.8 Flash-Next on 3x Tesla P100

Qwen3.8 Flash-Next (177B, 3B active) on Tesla P100s with [Scream-P100](https://github.com/Megla123/Scream-P100)'s
split engine: every layer is divided over the cards (attention and recurrent heads, every expert's FF width, the
output vocabulary), so they work on each token at the same time. The experts that do not fit in VRAM sit in a
page-locked RAM tier. This fork adds a three-card build with an even FF split, layer-by-layer read progress, and a
conversation cache that keeps long conversations on the GPUs or parks them on disk.

The numbers below are for the abliterated v2 build of UD-Q4_K_XL (the same layout as Unsloth's UD-Q4_K_XL).

![Qwen3.8 Flash-Next on 3x Tesla P100](docs/images/qwen38fn-3x.png)

## Results

3x Tesla P100-PCIE-16GB (PCIe 3.0 x16 / x16 / x8), Core i9-7900X, 92 GB DDR4.

| streams | story, total (each) | code, total | first token, short prompt |
| --- | ---: | ---: | ---: |
| 1 | **59.7** (60) | **69.7** | 0.09 s |
| 2 | **65.8** (36 / 34) | **76.5** | 1.35 s |
| 4 | **78.7** (21 / 22 / 21 / 22) | **74.8** | 2.73 s |

Against qwen38fn-2x on the same requests:

| streams | story total, this branch | story total, qwen38fn-2x | code total, this branch | code total, qwen38fn-2x |
| --- | ---: | ---: | ---: | ---: |
| 1 | 59.7 | 48.8 | 69.7 | 51.7 |
| 2 | 65.8 | 56.1 | 76.5 | 53.4 |
| 4 | 78.7 | 67.6 | 74.8 | 52.0 |

| prompt | read rate, this branch | first token | read rate, qwen38fn-2x | first token |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 534 tok/s | 3.8 s | 607 tok/s | 3.4 s |
| 8K tokens | 1030 tok/s | 8.0 s | 943 tok/s | 8.7 s |

## Run details

| | |
| --- | --- |
| Drafter | Strata's MTP draft layer (`--mtp <prep>/mtp-rt`), up to 4 drafts (`--spec 4`), n-gram lookup 15 |
| Drafts accepted | story 51% / code 85% |
| Tokens per verify window (1 / 2 / 4 streams) | story 2.14 / 2.14 / 1.84; code 3.56 / 3.87 / 2.72 |
| Context, K/V cache | 256K tokens, int8 |
| Experts in VRAM | 42.8% (41 GiB RAM tier), VRAM hit rate 92.5% |
| VRAM free a card after the load | 215 MiB / 215 MiB / 1883 MiB |
| System RAM, peak | engine 80.2 GiB (page-locked expert copies included), machine 82.8 of 91.7 GiB |
| Load time | 65 s |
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
CUDA_VISIBLE_DEVICES=0,1,2 \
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
FNX_EXPERT_RAM_GIB=41.0 \
FNX_P100_DMA=1 \
FNX_EXPERT_DYN_GIB=30.2 \
build3x/split/strata-split-3 \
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

`<prep>/mtp-rt` is Strata's draft layer prepared as upstream's guide shows (tools/mtp_rt.py). `FNX_EXPERT_RAM_GIB` and `FNX_EXPERT_DYN_GIB` size the RAM tier and the VRAM expert pool for 92 GB of RAM and 4 conversation slots; production here runs `--batch 1`, which leaves more VRAM for experts.

## Building

As upstream's guide describes (CUDA 12 for `sm_60`, a llama.cpp checkout for ggml), with these options:

```sh
cmake -S . -B build3x -DCMAKE_BUILD_TYPE=Release -DSCREAM_ENGINE_DIR="$PWD/engine" \
  -DCMAKE_CUDA_ARCHITECTURES=60 -DSTRATA_SPLIT_ARCH=60 -DSTRATA_SPLIT_CARDS=3 -DSTRATA_SPLIT_NEXP=512 -DSTRATA_SPLIT_PF_JOB=96 \
  -DSTRATA_GGML_DIR=<llama.cpp checkout>
cmake --build build3x --target strata-split-3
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
