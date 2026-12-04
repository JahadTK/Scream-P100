# Qwen4-35B-A3B on 3x Tesla P100

Qwen4-35B-A3B (35B, 3B active, plus a 20B n-gram embedding) on three Tesla P100s. This branch is upstream
[Scream-P100](https://github.com/Megla123/Scream-P100)'s Qwen4 port (its 8-heads-per-KV P100 attention, native Q6_K
experts, sub-chunk prompt kernels) with a **three-card split** of our own: 32 value heads dealt 11 / 11 / 10, all 16
query heads scored on every card over its own K/V positions (no zero-padded heads), the FF in 64-value units
(192 / 192 / 128), and the down experts in 32-value blocks on three cards (Q5_K as Q5_1, exact; Q6_K as Q8_0).
Every expert stays in VRAM.

![Qwen4-35B-A3B on 3x Tesla P100](docs/images/qwen4-3x.png)

## Results

3x Tesla P100-PCIE-16GB (PCIe 3.0 x16 / x16 / x8), Core i9-7900X, 92 GB DDR4, UD-Q4_K_XL, tokens/s.

| | fresh | code edits | doc edits | 39K read | first token | write after read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| this fork, 3 cards | **133.8** | **252.6** | **265.9** | **2236** | 17.4 s | **127.1** |
| this fork, 2 cards | 126.2 | 230.9 | 247.4 | 1905 | 20.4 s | 121.0 |
| upstream's build, 2 cards | 124.9 | 228.2 | 244.6 | 1824 | 21.3 s | 119.9 |

At the usual 175 W limit (stock clocks):

| | fresh | code edits | doc edits | 39K read | first token | write after read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| this fork, 3 cards | **133.9** | **252.5** | **265.7** | **2190** | 17.7 s | **130.0** |
| this fork, 2 cards | 125.9 | 227.2 | 246.7 | 1858 | 20.9 s | 121.9 |
| upstream's build, 2 cards | 124.9 | 228.0 | 245.2 | 1781 | 21.8 s | 119.1 |

Several conversations at once (`--batch 4`, our own client, distinct prompts per stream; measured earlier with the
clocks capped at 1227 MHz, so about 5-8% below stock):

| | story 1 / 2 / 4 streams | code 1 / 2 / 4 streams | 2K / 8K first token |
| --- | ---: | ---: | ---: |
| this fork, 3 cards | 108.0 / 144.9 / 170.6 | 139.9 / 164.6 / 191.9 | 1.35 s / 3.85 s |
| this fork, 2 cards | 102.1 / 128.8 / 139.8 | 134.1 / 154.8 / 175.2 | 1.45 s / 4.75 s |
| upstream's build, 2 cards | 100.7 / 128.9 / 148.6 | 132.5 / 150.2 / 170.0 | 1.47 s / 4.77 s |

## Run details

| | |
| --- | --- |
| Drafting | the GGUF's NextN layer (`--mtp nextn`), up to 4 drafts, n-gram lookup 15; 85% of drafts accepted |
| Context, K/V cache | 768K, int8 (1.29M positions free on three cards) |
| Experts in VRAM | all of them |
| VRAM free a card after the load | 373 / 373 / 3259 MiB |
| System RAM, peak | engine 36 GiB, machine 38 of 92 GiB |
| Load time | 135 s |
| Sampling | greedy (temperature 0) |

## Settings

Upstream's Qwen4 profile (`profile/qwen4-35b-q4_k_xl-768k.template.json`, which `setup.sh` writes), with three cards:

```sh
FNX_ARENA=1 \
FNX_CKPTS=12 \
FNX_CKPT_EVERY=16384 \
FNX_CLOCK_K=3 \
FNX_COPY_BLOCKS=16 \
FNX_COPY_THREADS=256 \
FNX_DMA_SPLIT=2 \
FNX_DRAFT_CALL_MS=1.5 \
FNX_DRAFT_MIN_P=0.7 \
FNX_DRAFT_ROW_MS=10 \
FNX_EXPERT_PROFILE=engine/data/expert-routes-q35.bin \
FNX_EXPERT_RAM_GIB=0 \
FNX_FOLD=7 \
FNX_HC1=5 \
FNX_MTP_NORM_STREAMS=1 \
FNX_NUMA_RING=0 \
FNX_P100_ATTN_DEC=1 \
FNX_P100_DMA=1 \
FNX_PF_ATTN_DEC=0 \
FNX_PF_CONV=3 \
FNX_PF_F16ACC=1 \
FNX_PF_GDN_CHUNK=0 \
FNX_PF_JOBV=6 \
FNX_PF_LEND=0 \
FNX_PF_MOE_Q8=0 \
FNX_PF_PASS=4 \
FNX_PF_PREP=1 \
FNX_PF_SP=1 \
FNX_PF_STAGE_ALL=0 \
FNX_PF_STAGE_MIB=1024 \
FNX_PF_STAGE_ROWS=256 \
FNX_PF_STAGE_USED=768 \
FNX_PF_TAIL_MIB=4096 \
FNX_PREFETCH=1 \
FNX_PREFETCH_MIN_T=2 \
FNX_PREFETCH_WANT=2 \
FNX_PROF=0 \
FNX_QSA_SEL=1 \
FNX_QSA_STAGE=1 \
FNX_QSA_TILE=1 \
FNX_READ_WINDOWS=144 \
FNX_ROUND_MS=27 \
FNX_ROUTE_PRIOR=0 \
FNX_ROWS_BT=128 \
FNX_ROWS_G1=4 \
FNX_SH_IN=0 \
CUDA_VISIBLE_DEVICES=0,1,2 \
build/split/strata-split-3 \
  --serve \
  --native <models>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp nextn \
  --draft-vocab engine/data/draft_vocab_sl.bin \
  --max-context 786432 \
  --spec 4 \
  --lookup 15 \
  --conversation-cache-mib 4000 \
  --batch 1
```

## Building

As upstream's guide describes (CUDA 12 for `sm_60`, a llama.cpp checkout for ggml), or with upstream's
`setup.sh --model qwen4_35b`, then:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSCREAM_ENGINE_DIR="$PWD/engine" \
  -DCMAKE_CUDA_ARCHITECTURES=60 -DSTRATA_SPLIT_ARCH=60 -DSCREAM_MODEL=q35 -DSTRATA_SPLIT_CARDS="2;3" \
  -DSTRATA_SPLIT_PF_JOB=96 -DSTRATA_GGML_DIR=<llama.cpp checkout>
cmake --build build --target strata-split-3
```

## How it was measured

Upstream's `bench.py` (fresh text, code and doc edits of a repeated file, a 38.8K-token read and the answer after it),
one slot, greedy, on one server for every column, so upstream's build and this fork see the same hardware. Clocks are
the P100's stock boost (1328 MHz); the limit was raised to 250 W for the chart, though the cards drew at most
197 / 211 / 190 W. At the usual 175 W limit the numbers are the same within about 2% (reads gain 2.5% at 250 W).

## The branches

| branch | model | cards |
| --- | --- | --- |
| [`qwen38fn-3x`](../../tree/qwen38fn-3x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 3 |
| [`qwen38fn-2x`](../../tree/qwen38fn-2x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 2 |
| [`qwen4-3x`](../../tree/qwen4-3x) | Qwen4-35B-A3B UD-Q4_K_XL | 3 |
| [`qwen4-2x`](../../tree/qwen4-2x) | Qwen4-35B-A3B UD-Q4_K_XL | 2 |

Upstream's own README, with the full guide to the engine, is [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).
This fork follows upstream (Megla123/Scream-P100) and keeps its licence.
