# Qwen4-35B-A3B on 3x Tesla P100

Qwen4-35B-A3B (35B, 3B active, plus a 20B n-gram embedding) on three Tesla P100s. This branch is upstream
[Scream-P100](https://github.com/Megla123/Scream-P100)'s Qwen4 port (its 8-heads-per-KV P100 attention, native Q6_K
experts, sub-chunk prompt kernels) with a **three-card split** of our own: 32 value heads dealt 11 / 11 / 10, all 16
query heads scored on every card over its own K/V positions (no zero-padded heads), the FF in 64-value units
(192 / 192 / 128), and the down experts in 32-value blocks on three cards (Q5_K as Q5_1, exact; Q6_K as Q8_0).
Every expert stays in VRAM. Drafting uses a Qwen4 draft vocabulary
(`engine/data/draft_vocab_sl_qwen4.bin`: the sl vocabulary plus the 685 tokens that cover 99.5% of Qwen4's own
output; 3.35% of its tokens could never be drafted before).

![Qwen4-35B-A3B on 3x Tesla P100](docs/images/qwen4-3x.png)

## Results

3x Tesla P100-PCIE-16GB (PCIe 3.0 x16 / x16 / x8), Core i9-7900X, 92 GB DDR4, UD-Q4_K_XL, tokens/s.

| | fresh | code edits | doc edits | 39K read | first token | write after read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| this fork, 3 cards | **133.0** | **249.9** | **265.2** | **2189** | 17.7 s | **131.2** |
| this fork, 2 cards | 126.9 | 227.5 | 246.6 | 1859 | 20.9 s | 120.4 |
| upstream's build, 2 cards | 124.6 | 227.5 | 244.8 | 1780 | 21.8 s | 120.4 |

With the limit raised to 250 W (an earlier run, before the Qwen4 draft vocabulary; the cards drew at most 211 W, so only
reads gain, about 2.5%):

| | fresh | code edits | doc edits | 39K read | first token | write after read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| this fork, 3 cards | **133.8** | **252.6** | **265.9** | **2236** | 17.4 s | **127.1** |
| this fork, 2 cards | 126.2 | 230.9 | 247.4 | 1905 | 20.4 s | 121.0 |
| upstream's build, 2 cards | 124.9 | 228.2 | 244.6 | 1824 | 21.3 s | 119.9 |

Several conversations at once (`--batch 4`, 262K context, our own client, distinct prompts per stream; totals in
tokens/s):

| | story 1 / 2 / 4 streams | code 1 / 2 / 4 streams | 2K / 8K read |
| --- | ---: | ---: | ---: |
| this fork, 3 cards | 112.8 / 151.5 / 158.9 | 143.7 / 169.4 / 187.4 | 1582 / 2215 |
| this fork, 2 cards | 107.4 / 131.8 / 162.5 | 142.0 / 163.9 / 191.0 | 1537 / 1886 |
| upstream's build, 2 cards | 106.2 / 136.1 / 148.6 | 140.3 / 163.1 / 184.3 | 1484 / 1810 |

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

Known issue: on three cards the greedy answers differed between runs in 2 of about 14 runs (same binary and settings,
no errors), so the three-card path probably has a rare race still to find; two cards were bit-stable across 25 runs.

## Settings

Upstream's Qwen4 profile (`profile/qwen4-35b-q4_k_xl-768k.template.json`, which `setup.sh` writes) with the Qwen4
draft vocabulary, on three cards:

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
  --draft-vocab engine/data/draft_vocab_sl_qwen4.bin \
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
the P100's stock boost (1328 MHz), the power limit 175 W, nothing else running; one clean pass each, 4 Dec 2026.

## The branches

| branch | model | cards |
| --- | --- | --- |
| [`qwen38fn-3x`](../../tree/qwen38fn-3x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 3 |
| [`qwen38fn-2x`](../../tree/qwen38fn-2x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 2 |
| [`qwen4-3x`](../../tree/qwen4-3x) | Qwen4-35B-A3B UD-Q4_K_XL | 3 |
| [`qwen4-2x`](../../tree/qwen4-2x) | Qwen4-35B-A3B UD-Q4_K_XL | 2 |

Upstream's own README, with the full guide to the engine, is [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).
This fork follows upstream (Megla123/Scream-P100) and keeps its licence.
